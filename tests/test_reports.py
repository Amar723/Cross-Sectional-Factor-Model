"""Smoke tests for the markdown report renderer."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from csfm.eval.reports import _format_markdown, render_report


def test_format_markdown_does_not_crash_on_empty_inputs():
    out = _format_markdown(
        run_id="default",
        summary={},
        ann={},
        turn={},
        ic_summary={},
        decile_table=pd.DataFrame(),
    )
    assert "CSFM run report" in out
    assert "default" in out


def test_format_markdown_renders_metrics():
    out = _format_markdown(
        run_id="r1",
        summary={"sharpe": 1.5, "ann_return": 0.18},
        ann={"ann_return": 0.18, "ann_vol": 0.12, "sharpe": 1.5, "max_drawdown": -0.1},
        turn={"avg_turnover": 0.4, "median_turnover": 0.35},
        ic_summary={"hit_rate": 0.55, "n_dates": 200},
        decile_table=pd.DataFrame(),
    )
    assert "1.50" in out
    assert "55.00%" in out


def test_render_report_writes_md_when_no_pnl(tmp_path, tmp_settings, monkeypatch):
    """If there's no PnL, the renderer should still write a markdown skeleton."""
    monkeypatch.setattr(tmp_settings, "project_root", tmp_path, raising=False)
    runs_dir = tmp_path / "runs" / "default"
    runs_dir.mkdir(parents=True)
    (runs_dir / "backtest_summary.json").write_text(json.dumps({"sharpe": 1.0}))

    md = render_report(tmp_settings, run_id="default")
    assert Path(md).exists()
    assert Path(md).read_text().startswith("# CSFM run report")
