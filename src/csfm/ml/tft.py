"""Transformer ranker (a simplified TFT-style model).

Architecture:

* Per-symbol input: a ``(lookback, n_features)`` tensor of factor values.
* Static covariates: sector embedding + market-cap bucket embedding.
* Trunk: a small Transformer encoder along the time axis.
* Head: cross-attention pools the time axis to a (1, hidden) summary,
  concatenated with the static embeddings, then a linear head emits a
  scalar score.
* Loss: listwise softmax cross-entropy between ``softmax(score)`` and
  ``softmax(forward_return)`` per date (a ListNet-style ranking loss).

This module imports ``torch`` lazily so the rest of the package works
without the optional ``[torch]`` extra installed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..config import Settings
from ..logging_setup import get_logger
from .dataset import build_dataset, split_train_test
from .factor_selection import daily_rank_ic

log = get_logger(__name__)

if TYPE_CHECKING:  # pragma: no cover
    pass


def _require_torch() -> tuple[Any, Any, Any]:
    try:
        import pytorch_lightning as pl
        import torch
        from torch import nn
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "PyTorch / pytorch-lightning not installed. "
            "Run `pip install -e '.[torch]'` to enable the TFT trainer."
        ) from e
    return torch, nn, pl


# ---------------------------------------------------------------------------
# windowing helpers
# ---------------------------------------------------------------------------


@dataclass
class WindowedSamples:
    """A windowed version of the (X, y, dates, symbols) panel."""

    X: np.ndarray  # (n_samples, lookback, n_features)
    y: np.ndarray  # (n_samples,)
    static: np.ndarray  # (n_samples, n_static_features) -- ints
    dates: np.ndarray  # (n_samples,) np.datetime64[D]
    symbols: np.ndarray  # (n_samples,)


def build_windows(
    X: pd.DataFrame,
    y: pd.Series,
    sectors: pd.Series,
    mcap_buckets: pd.Series,
    lookback: int,
) -> WindowedSamples:
    """Convert long-form (X, y) to per-symbol fixed-length lookback windows.

    Each output sample is anchored at date ``t``: features come from
    ``[t - lookback + 1, t]`` and the label is ``y_t`` (the 5-day forward
    excess return). Symbols whose history is shorter than ``lookback`` are
    skipped at the affected dates.
    """
    feat = X.sort_index(level=["symbol", "date"])
    feat_cols = list(feat.columns)
    rows_X: list[np.ndarray] = []
    rows_y: list[float] = []
    rows_static: list[tuple[int, int]] = []
    rows_dates: list[np.datetime64] = []
    rows_symbols: list[str] = []

    sec_map = {s: i for i, s in enumerate(sorted(sectors.dropna().unique()))}
    mc_map = {b: i for i, b in enumerate(sorted(mcap_buckets.dropna().unique()))}

    for sym, sub in feat.groupby(level="symbol", sort=False):
        sub_X = sub.to_numpy(dtype=np.float32)
        sub_y = y.reindex(sub.index).to_numpy(dtype=np.float32)
        sub_dates = sub.index.get_level_values("date").to_numpy()
        if sub_X.shape[0] < lookback:
            continue
        sec = sectors.get(sym, "Unknown")
        mcb = mcap_buckets.get(sym, "Unknown")
        sec_id = sec_map.get(sec, len(sec_map))
        mc_id = mc_map.get(mcb, len(mc_map))
        for t in range(lookback - 1, sub_X.shape[0]):
            yt = sub_y[t]
            if not np.isfinite(yt):
                continue
            rows_X.append(sub_X[t - lookback + 1 : t + 1])
            rows_y.append(float(yt))
            rows_static.append((sec_id, mc_id))
            rows_dates.append(sub_dates[t])
            rows_symbols.append(str(sym))

    if not rows_X:
        return WindowedSamples(
            X=np.empty((0, lookback, len(feat_cols)), dtype=np.float32),
            y=np.empty(0, dtype=np.float32),
            static=np.empty((0, 2), dtype=np.int64),
            dates=np.empty(0, dtype="datetime64[ns]"),
            symbols=np.empty(0, dtype=object),
        )
    return WindowedSamples(
        X=np.stack(rows_X, axis=0),
        y=np.array(rows_y, dtype=np.float32),
        static=np.array(rows_static, dtype=np.int64),
        dates=np.array(rows_dates),
        symbols=np.array(rows_symbols, dtype=object),
    )


def mcap_buckets_from_log_mcap(log_mcap: pd.Series, n_buckets: int = 10) -> pd.Series:
    """Quantile-bucket symbols by log market-cap (one bucket per symbol)."""
    by_sym = log_mcap.groupby(level="symbol").mean().dropna()
    if by_sym.empty:
        return pd.Series(dtype=object)
    bins = pd.qcut(by_sym, n_buckets, labels=False, duplicates="drop")
    return bins.astype("Int64").astype(str).rename("mcap_bucket")


# ---------------------------------------------------------------------------
# model + trainer (torch-only)
# ---------------------------------------------------------------------------


def _build_model_classes():
    """Lazily build the LightningModule + Dataset classes."""
    torch, nn, pl = _require_torch()
    # torch is imported lazily, so its classes are runtime values: bind them to Any-typed names
    module_base: Any = nn.Module
    lightning_base: Any = pl.LightningModule
    dataset_base: Any = torch.utils.data.Dataset

    class _ListNetLoss(module_base):
        """Listwise softmax cross-entropy ranking loss (ListNet).

        For each unique group (= date), we compute
        ``-sum( softmax(y) * log_softmax(scores) )``. We aggregate over all
        groups in a way that always retains the gradient w.r.t. ``scores``
        even if every group has < 2 members (returns ``0 * scores.sum()``).
        """

        def forward(
            self,
            scores: Any,
            labels: Any,
            group_ids: Any,
        ) -> Any:
            unique = torch.unique(group_ids)
            total = scores.sum() * 0.0  # gradient-attached zero
            count = 0
            for g in unique:
                mask = group_ids == g
                if mask.sum().item() < 2:
                    continue
                s = scores[mask]
                y = labels[mask]
                log_ps = torch.log_softmax(s, dim=0)
                py = torch.softmax(y, dim=0)
                total = total + (-(py * log_ps).sum())
                count += 1
            if count == 0:
                return total
            return total / count

    class _TransformerRanker(lightning_base):
        def __init__(
            self,
            n_features: int,
            n_sectors: int,
            n_mcap: int,
            hidden_size: int = 64,
            num_heads: int = 4,
            dropout: float = 0.1,
            learning_rate: float = 1e-3,
        ) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.input_proj = nn.Linear(n_features, hidden_size)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.sector_emb = nn.Embedding(n_sectors + 1, hidden_size // 2)
            self.mcap_emb = nn.Embedding(n_mcap + 1, hidden_size // 2)
            self.head = nn.Sequential(
                nn.Linear(hidden_size + hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 1),
            )
            self.loss_fn = _ListNetLoss()

        def forward(self, x: Any, static: Any) -> Any:
            h = self.input_proj(x)
            h = self.encoder(h)
            pooled = h.mean(dim=1)
            sec = self.sector_emb(static[:, 0])
            mcb = self.mcap_emb(static[:, 1])
            stat = torch.cat([sec, mcb], dim=-1)
            cat = torch.cat([pooled, stat], dim=-1)
            return self.head(cat).squeeze(-1)

        def training_step(self, batch, batch_idx):
            x, static, y, group = batch
            scores = self(x, static)
            loss = self.loss_fn(scores, y, group)
            self.log("train_loss", loss, prog_bar=True)
            return loss

        def validation_step(self, batch, batch_idx):
            x, static, y, group = batch
            scores = self(x, static)
            loss = self.loss_fn(scores, y, group)
            self.log("val_loss", loss, prog_bar=True)
            return loss

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)

    class _PerDateBatchDataset(dataset_base):
        """One example per cross-section date: list of all symbols on that date."""

        def __init__(self, ws: WindowedSamples) -> None:
            self.ws = ws
            self.dates_unique, self.start = np.unique(ws.dates, return_index=True)
            self.start = np.append(self.start, len(ws.dates))

        def __len__(self) -> int:
            return len(self.dates_unique)

        def __getitem__(self, i: int):
            lo = self.start[i]
            hi = self.start[i + 1]
            x = torch.from_numpy(self.ws.X[lo:hi])
            static = torch.from_numpy(self.ws.static[lo:hi])
            y = torch.from_numpy(self.ws.y[lo:hi])
            group = torch.full((hi - lo,), i, dtype=torch.long)
            return x, static, y, group

        @staticmethod
        def collate(batch):
            xs, statics, ys, groups = zip(*batch, strict=False)
            return (
                torch.cat(xs, dim=0),
                torch.cat(statics, dim=0),
                torch.cat(ys, dim=0),
                torch.cat(groups, dim=0),
            )

    return _TransformerRanker, _PerDateBatchDataset, _ListNetLoss


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def train_tft(s: Settings, run_id: str = "default") -> dict:
    """Train the Transformer ranker with listwise loss, persist OOS scores."""
    torch, _, pl = _require_torch()
    TransformerRanker, BatchDS, _ = _build_model_classes()

    ds = build_dataset(s)
    train_ds, test_ds = split_train_test(
        ds,
        s.splits.train_start,
        s.splits.train_end,
        s.splits.test_start,
        s.splits.test_end,
        purge_days=s.cv.purge_horizon_days,
    )

    # Static covariates: sector + log-mcap bucket per symbol.
    from ..data.universe import build_universe

    universe = build_universe(s, refresh=False).set_index("symbol")
    sectors = universe["sector"]
    # Use price-based proxy for log mcap: if no fundamentals, set bucket = 0.
    log_mcap = pd.Series(0.0, index=ds.X.index)
    mcap_buckets = mcap_buckets_from_log_mcap(log_mcap, n_buckets=10).reindex(
        ds.X.index.get_level_values("symbol").unique()
    )

    lookback = s.models.tft.lookback_days

    log.info("Building TFT windows (lookback=%d)...", lookback)
    train_w = build_windows(train_ds.X, train_ds.y, sectors, mcap_buckets, lookback)
    test_w = build_windows(test_ds.X, test_ds.y, sectors, mcap_buckets, lookback)
    if train_w.X.shape[0] == 0:
        raise RuntimeError("Empty training windows -- need more history.")

    n_features = train_w.X.shape[-1]
    n_sectors = (
        int(max(train_w.static[:, 0].max(), test_w.static[:, 0].max() if test_w.X.size else 0)) + 1
    )
    n_mcap = (
        int(max(train_w.static[:, 1].max(), test_w.static[:, 1].max() if test_w.X.size else 0)) + 1
    )

    model = TransformerRanker(
        n_features=n_features,
        n_sectors=n_sectors,
        n_mcap=n_mcap,
        hidden_size=s.models.tft.hidden_size,
        num_heads=s.models.tft.num_heads,
        dropout=s.models.tft.dropout,
        learning_rate=s.models.tft.learning_rate,
    )

    train_loader = torch.utils.data.DataLoader(
        BatchDS(train_w),
        batch_size=1,
        shuffle=True,
        num_workers=s.models.tft.num_workers,
        collate_fn=BatchDS.collate,
    )
    val_loader = torch.utils.data.DataLoader(
        BatchDS(test_w) if test_w.X.size else BatchDS(train_w),
        batch_size=1,
        shuffle=False,
        num_workers=s.models.tft.num_workers,
        collate_fn=BatchDS.collate,
    )

    out_dir = Path(s.project_root) / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = pl.Trainer(
        max_epochs=s.models.tft.max_epochs,
        log_every_n_steps=10,
        enable_progress_bar=False,
        default_root_dir=str(out_dir / "lightning_logs"),
    )
    trainer.fit(model, train_loader, val_loader)

    # Generate OOS scores
    test_metrics: dict[str, float] = {"test_n_dates": 0}
    if test_w.X.size > 0:
        model.eval()
        with torch.no_grad():
            preds = model(torch.from_numpy(test_w.X), torch.from_numpy(test_w.static)).cpu().numpy()
        scores_df = pd.DataFrame(
            {
                "date": pd.to_datetime(test_w.dates),
                "symbol": test_w.symbols,
                "score": preds,
            }
        )
        scores_df.to_parquet(out_dir / "scores_tft.parquet", index=False)
        s_test = scores_df.set_index(["date", "symbol"])["score"]
        ic = daily_rank_ic(s_test, test_ds.y)
        test_metrics = {
            "test_ic_mean": float(ic.mean()) if len(ic) else float("nan"),
            "test_ic_std": float(ic.std()) if len(ic) else float("nan"),
            "test_icir": float(ic.mean() / ic.std()) if len(ic) and ic.std() > 0 else float("nan"),
            "test_n_dates": len(ic),
        }
    (out_dir / "tft_metrics.json").write_text(json.dumps(test_metrics, indent=2, default=str))
    return {"run_id": run_id, **test_metrics}
