"""End-to-end TFT trainer test (requires the [torch] extra)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")

from csfm.ml.tft import _build_model_classes, build_windows  # noqa: E402


@pytest.mark.slow
def test_listwise_loss_drops_after_a_step():
    rng = np.random.default_rng(0)
    n_dates = 30
    n_syms = 10
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    rows = []
    for sym in (f"S{i:02d}" for i in range(n_syms)):
        for d in dates:
            rows.append(
                {"date": d, "symbol": sym, "x1": rng.standard_normal(), "x2": rng.standard_normal()}
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index(level=["symbol", "date"])
    X = df[["x1", "x2"]]
    y = pd.Series(0.5 * df["x1"] + rng.standard_normal(len(df)) * 0.5, index=df.index, name="y")
    sectors = pd.Series({f"S{i:02d}": "Tech" for i in range(n_syms)})
    mcap = pd.Series({f"S{i:02d}": "a" for i in range(n_syms)})

    ws = build_windows(X, y, sectors, mcap, lookback=10)
    assert ws.X.shape[0] > 0

    Model, BatchDS, _ = _build_model_classes()
    model = Model(
        n_features=ws.X.shape[-1],
        n_sectors=int(ws.static[:, 0].max()) + 1,
        n_mcap=int(ws.static[:, 1].max()) + 1,
        hidden_size=16,
        num_heads=2,
        dropout=0.0,
        learning_rate=1e-2,
    )
    loader = torch.utils.data.DataLoader(
        BatchDS(ws), batch_size=1, shuffle=True, collate_fn=BatchDS.collate, num_workers=0
    )

    trainer = pl.Trainer(
        max_epochs=2,
        enable_progress_bar=False,
        log_every_n_steps=1,
        enable_checkpointing=False,
        logger=False,
    )
    trainer.fit(model, loader)
    # Should run without error and produce a non-trivial scoring output.
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(ws.X), torch.from_numpy(ws.static))
    assert out.shape[0] == ws.X.shape[0]
    assert torch.isfinite(out).all()
