"""Per-date z-score ensemble of multiple model scores.

Each model's scores are z-scored cross-sectionally per date so they're on
a comparable scale, then a weighted average produces the ensemble score.
Weights default to ``Settings.models.ensemble.weights``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Settings
from ..logging_setup import get_logger

log = get_logger(__name__)


def zscore_per_date(s: pd.Series) -> pd.Series:
    """Cross-sectional z-score per date (mean=0, std=1)."""
    grp = s.groupby(level="date")
    mean = grp.transform("mean")
    std = grp.transform("std")
    return (s - mean) / std.replace(0, np.nan)


def ensemble_scores(
    scores_by_model: dict[str, pd.Series],
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Weighted-average per-date z-score across models.

    Models with no scores (empty Series) are silently dropped.
    """
    available = {k: v for k, v in scores_by_model.items() if v is not None and not v.empty}
    if not available:
        return pd.Series(dtype=float, name="score")

    weights = weights or {k: 1.0 / len(available) for k in available}
    z = {k: zscore_per_date(v.rename("score")) for k, v in available.items()}

    aligned = pd.concat(z, axis=1, join="outer")
    aligned.columns = pd.Index(list(z.keys()))
    w = pd.Series({k: weights.get(k, 0.0) for k in aligned.columns}, dtype=float)
    if w.sum() <= 0:
        w = pd.Series(1.0 / aligned.shape[1], index=aligned.columns)
    w = w / w.sum()
    out = aligned.fillna(0.0).dot(w)
    return out.rename("score")


def combine_runs(s: Settings, run_id: str = "default") -> Path:
    """Read each per-model parquet under ``runs/<run_id>``, write the ensemble."""
    out_dir = Path(s.project_root) / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = {
        "lgbm": out_dir / "scores_lgbm.parquet",
        "tft": out_dir / "scores_tft.parquet",
    }
    scores: dict[str, pd.Series] = {}
    for name, p in candidates.items():
        if p.exists():
            frame = pd.read_parquet(p)
            frame["date"] = pd.to_datetime(frame["date"])
            scores[name] = frame.set_index(["date", "symbol"])["score"]
    if not scores:
        raise RuntimeError(f"No model scores found in {out_dir}")
    weights = s.models.ensemble.weights
    ens = ensemble_scores(scores, weights=weights)
    out_path = out_dir / "scores_ensemble.parquet"
    ens.reset_index().to_parquet(out_path, index=False)
    log.info("Ensemble (%s) -> %s", ", ".join(scores.keys()), out_path)
    return out_path


def load_ensemble_scores(s: Settings, run_id: str = "default") -> pd.Series:
    p = Path(s.project_root) / "runs" / run_id / "scores_ensemble.parquet"
    if not p.exists():
        return pd.Series(dtype=float, name="score")
    frame = pd.read_parquet(p)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.set_index(["date", "symbol"])["score"].rename("score")
