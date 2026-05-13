"""CVXPY long-short optimizer tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.portfolio.optimizer import optimize_long_short


def _setup(n: int = 21, seed: int = 0) -> tuple[pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    syms = [f"S{i:02d}" for i in range(n)]
    scores = pd.Series(rng.standard_normal(n), index=syms)
    sec_cycle = ["Tech", "Health", "Energy"]
    sectors = pd.Series([sec_cycle[i % 3] for i in range(n)], index=syms, name="sector")
    betas = pd.Series(0.5 + 1.0 * rng.random(n), index=syms, name="beta")
    return scores, sectors, betas


def test_optimizer_dollar_neutral():
    scores, sectors, betas = _setup()
    w = optimize_long_short(scores, sectors, betas, prev_w=pd.Series(dtype=float))
    assert abs(w.sum()) < 1e-6


def test_optimizer_respects_gross_leverage():
    scores, sectors, betas = _setup()
    w = optimize_long_short(scores, sectors, betas, prev_w=pd.Series(dtype=float), gross=2.0)
    assert w.abs().sum() <= 2.0 + 1e-4


def test_optimizer_respects_per_name_cap():
    scores, sectors, betas = _setup()
    w = optimize_long_short(
        scores, sectors, betas, prev_w=pd.Series(dtype=float), per_name_max=0.05
    )
    assert w.abs().max() <= 0.05 + 1e-6


def test_optimizer_sector_neutral():
    scores, sectors, betas = _setup()
    w = optimize_long_short(
        scores,
        sectors,
        betas,
        prev_w=pd.Series(dtype=float),
        sector_neutral=True,
        beta_neutral=False,
    )
    by_sector = w.groupby(sectors).sum()
    assert by_sector.abs().max() < 1e-5


def test_optimizer_beta_neutral():
    scores, sectors, betas = _setup()
    w = optimize_long_short(
        scores,
        sectors,
        betas,
        prev_w=pd.Series(dtype=float),
        sector_neutral=False,
        beta_neutral=True,
    )
    assert abs(float(np.dot(w.to_numpy(), betas.reindex(w.index).to_numpy()))) < 1e-5


def test_optimizer_turnover_penalty_pulls_toward_prev():
    scores, sectors, betas = _setup()
    # Build a prev_w that already satisfies all constraints so it's reachable.
    prev = optimize_long_short(
        scores, sectors, betas, prev_w=pd.Series(dtype=float), turnover_lambda=0.0
    )
    # Now solve again with a perturbed score and a huge turnover penalty;
    # the high-penalty solution should be much closer to ``prev`` than the
    # unpenalised one.
    rng = np.random.default_rng(42)
    perturbed = scores + 0.5 * rng.standard_normal(len(scores))
    w_no_pen = optimize_long_short(perturbed, sectors, betas, prev_w=prev, turnover_lambda=0.0)
    w_high_pen = optimize_long_short(perturbed, sectors, betas, prev_w=prev, turnover_lambda=10.0)
    assert (w_high_pen - prev).abs().sum() < (w_no_pen - prev).abs().sum()


def test_optimizer_handles_empty_scores():
    w = optimize_long_short(
        pd.Series(dtype=float),
        pd.Series(dtype=str),
        pd.Series(dtype=float),
        prev_w=pd.Series(dtype=float),
    )
    assert w.empty
