"""LightGBM LambdaRank trainer with optional Optuna hyperparameter tuning.

The cross-sectional ranking problem is mapped to LightGBM's ``LGBMRanker``
by treating each date as a query group: candidate stocks are ranked
within the date by their factor vectors. The label is mapped to a small
integer relevance grade by 5-quantile bucketing of the cross-sectional
forward return.

The training loop uses :class:`csfm.ml.cv.PurgedKFold` so a parameter set
is scored on out-of-fold rank IC within the training window. Out-of-sample
scores then come from a walk-forward: one refit per test year, each on labels
fully known before that year (see :func:`_walk_forward`).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna as _optuna
import pandas as pd

from ..config import Settings
from ..logging_setup import get_logger
from .cv import PurgedKFold
from .dataset import TrainingDataset, build_dataset, group_sizes_per_date, split_train_test
from .factor_selection import daily_rank_ic

log = get_logger(__name__)
_optuna.logging.set_verbosity(_optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# label bucketisation for ranking
# ---------------------------------------------------------------------------


def bucketize_labels_per_date(
    y: pd.Series,
    n_buckets: int = 5,
) -> pd.Series:
    """Map cross-sectional forward returns to integer relevance grades 0..n-1.

    LightGBM's LambdaRank objective wants non-negative integer relevance.
    We bucket per-date so the relevance is always cross-sectional.
    """

    def _bucket(g: pd.Series) -> pd.Series:
        if g.size < n_buckets:
            return pd.Series(0, index=g.index, dtype=np.int32)
        return pd.qcut(g, n_buckets, labels=False, duplicates="drop").astype(np.int32)

    return y.groupby(level="date", group_keys=False).transform(_bucket).fillna(0).astype(np.int32)


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------


@dataclass
class LGBMArtifacts:
    model: lgb.LGBMRanker
    feature_cols: list[str]
    best_params: dict[str, Any]
    cv_score: float
    test_metrics: dict[str, float]


def _fit_one(
    params: dict[str, Any],
    Xt: pd.DataFrame,
    yt: pd.Series,
    dt: pd.DatetimeIndex,
    Xv: pd.DataFrame,
    yv: pd.Series,
    dv: pd.DatetimeIndex,
) -> tuple[lgb.LGBMRanker, float]:
    """Fit on (Xt, yt) with date-grouped queries, evaluate cross-sectional rank IC on val."""
    if Xt.empty or Xv.empty:
        raise ValueError("Empty train or validation slice")
    yt_buck = bucketize_labels_per_date(yt)
    yv_buck = bucketize_labels_per_date(yv)
    gt = group_sizes_per_date(dt)
    gv = group_sizes_per_date(dv)

    ctor_params = dict(params)
    early = ctor_params.pop("early_stopping_rounds", 50)
    eval_at = ctor_params.pop("eval_at", [50])

    model = lgb.LGBMRanker(**ctor_params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            Xt,
            yt_buck.to_numpy(),
            group=gt,
            eval_set=[(Xv, yv_buck.to_numpy())],
            eval_group=[gv],
            eval_at=eval_at,
            callbacks=[
                lgb.early_stopping(early, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
    score_v = model.predict(Xv, num_iteration=model.best_iteration_)
    pred = pd.Series(score_v, index=Xv.index, name="score")
    ic = daily_rank_ic(pred, yv).mean()
    return model, float(ic if pd.notna(ic) else 0.0)


def _params_from_settings(s: Settings) -> dict[str, Any]:
    g = s.models.lgbm
    return {
        "objective": g.objective,
        "n_estimators": g.n_estimators,
        "learning_rate": g.learning_rate,
        "num_leaves": g.num_leaves,
        "min_child_samples": g.min_child_samples,
        "feature_fraction": g.feature_fraction,
        "bagging_fraction": g.bagging_fraction,
        "bagging_freq": g.bagging_freq,
        "lambda_l2": g.lambda_l2,
        "early_stopping_rounds": g.early_stopping_rounds,
        "eval_at": g.eval_at,
        "n_jobs": g.n_jobs,
        "random_state": g.seed,
        "verbose": -1,
    }


def _purged_cv_score(
    base_params: dict[str, Any],
    ds: TrainingDataset,
    cv: PurgedKFold,
) -> float:
    """Mean out-of-fold cross-sectional rank IC."""
    folds = cv.split(ds.dates)
    scores: list[float] = []
    for f in folds:
        if f.train_idx.size == 0 or f.test_idx.size == 0:
            continue
        Xt = ds.X.iloc[f.train_idx].sort_index(level=["date", "symbol"])
        yt = ds.y.iloc[f.train_idx].sort_index(level=["date", "symbol"])
        dt = pd.DatetimeIndex(ds.dates[f.train_idx]).sort_values()
        Xv = ds.X.iloc[f.test_idx].sort_index(level=["date", "symbol"])
        yv = ds.y.iloc[f.test_idx].sort_index(level=["date", "symbol"])
        dv = pd.DatetimeIndex(ds.dates[f.test_idx]).sort_values()
        try:
            _, score = _fit_one(base_params, Xt, yt, dt, Xv, yv, dv)
            scores.append(score)
        except Exception as e:
            log.warning("CV fold %d failed: %s", f.fold, e)
    return float(np.mean(scores)) if scores else float("nan")


def _suggest_params(trial: _optuna.Trial, base: dict[str, Any]) -> dict[str, Any]:
    p = dict(base)
    p["learning_rate"] = trial.suggest_float("learning_rate", 1e-3, 0.2, log=True)
    p["num_leaves"] = trial.suggest_int("num_leaves", 16, 255)
    p["min_child_samples"] = trial.suggest_int("min_child_samples", 20, 500)
    p["feature_fraction"] = trial.suggest_float("feature_fraction", 0.5, 1.0)
    p["bagging_fraction"] = trial.suggest_float("bagging_fraction", 0.5, 1.0)
    p["lambda_l2"] = trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True)
    return p


def train_lgbm(
    s: Settings,
    run_id: str = "default",
    optuna_search: bool = False,
    optuna: bool | None = None,
) -> dict[str, Any]:
    """Train, optionally tune via Optuna, persist a LightGBM ranker.

    Parameters
    ----------
    s : Settings
    run_id : str
        Output directory under ``runs/<run_id>``.
    optuna_search : bool
        Run Optuna over purged folds.
    optuna : bool | None
        CLI alias -- when set overrides ``optuna_search``.
    """
    if optuna is not None:
        optuna_search = bool(optuna)
    use_optuna = optuna_search
    ds = build_dataset(s)
    labeled = ds.y.notna().to_numpy()
    known_ds = TrainingDataset(
        X=ds.X.loc[labeled],
        y=ds.y.loc[labeled],
        dates=pd.DatetimeIndex(ds.dates[labeled]),
        feature_cols=ds.feature_cols,
    )
    train_ds, test_ds = split_train_test(
        known_ds,
        s.splits.train_start,
        s.splits.train_end,
        s.splits.test_start,
        s.splits.test_end,
        purge_days=s.cv.purge_horizon_days,
    )
    cv = PurgedKFold.from_settings(s)
    base = _params_from_settings(s)

    best_params = base
    best_cv = float("-inf")
    if use_optuna:
        log.info(
            "Running Optuna (n_trials=%d, timeout=%ss)",
            s.models.optuna.n_trials,
            s.models.optuna.timeout_seconds,
        )

        def objective(trial: _optuna.Trial) -> float:
            p = _suggest_params(trial, base)
            score = _purged_cv_score(p, train_ds, cv)
            return -1e6 if not np.isfinite(score) else score

        study = _optuna.create_study(direction="maximize")
        study.optimize(
            objective,
            n_trials=s.models.optuna.n_trials,
            timeout=s.models.optuna.timeout_seconds,
            show_progress_bar=False,
        )
        best_params = {**base, **study.best_params}
        best_cv = float(study.best_value)
    else:
        best_cv = _purged_cv_score(base, train_ds, cv)

    # Out-of-sample scores: walk forward through the test window, refitting each year.
    model, s_test = _walk_forward(s, ds, best_params)
    test_metrics: dict[str, float] = {}
    if not s_test.empty:
        ic = daily_rank_ic(s_test, test_ds.y)
        test_metrics = {
            "test_ic_mean": float(ic.mean()) if len(ic) else float("nan"),
            "test_ic_std": float(ic.std()) if len(ic) else float("nan"),
            "test_icir": float(ic.mean() / ic.std()) if len(ic) and ic.std() > 0 else float("nan"),
            "test_n_dates": len(ic),
        }
        _persist_scores(s, run_id, s_test)

    artifacts = LGBMArtifacts(
        model=model,
        feature_cols=ds.feature_cols,
        best_params=best_params,
        cv_score=best_cv,
        test_metrics=test_metrics,
    )
    _persist_lgbm(s, run_id, artifacts)
    return {
        "run_id": run_id,
        "cv_ic_mean": best_cv,
        **test_metrics,
        "n_features": len(ds.feature_cols),
        "n_train_rows": len(train_ds.X),
        "n_test_rows": len(test_ds.X),
    }


def _fit_on(
    params: dict[str, Any], ds: TrainingDataset, mask: np.ndarray, span: pd.Timedelta
) -> lgb.LGBMRanker:
    """Fit on the masked rows; the last 15% of their dates is the early-stopping set.

    Fit rows whose label (``span`` long) reaches that set are purged, so early stopping
    is judged on returns the fit never saw.
    """
    dates = pd.DatetimeIndex(ds.dates[mask])
    uniq = dates.unique().sort_values()
    cut = uniq[min(len(uniq) - 1, int(0.85 * len(uniq)))]
    fit, val = mask & (ds.dates + span < cut), mask & (ds.dates >= cut)
    model, _ = _fit_one(
        params,
        ds.X.loc[fit],
        ds.y.loc[fit],
        pd.DatetimeIndex(ds.dates[fit]),
        ds.X.loc[val],
        ds.y.loc[val],
        pd.DatetimeIndex(ds.dates[val]),
    )
    return model


def _walk_forward(
    s: Settings, ds: TrainingDataset, params: dict[str, Any]
) -> tuple[lgb.LGBMRanker, pd.Series]:
    """Score each test year with a model fitted only on labels fully known before it.
    Rows with no label yet are still scored (they are the live book).

    A row dated ``t`` has a label ending about ``cv.purge_horizon_days`` later, so a
    model scoring from ``lo`` trains on rows with ``t + purge < lo`` (expanding
    window from ``splits.train_start``). This is how the model would have run live.
    """
    span = pd.Timedelta(days=s.cv.purge_horizon_days)
    t0, t1 = pd.Timestamp(s.splits.test_start), pd.Timestamp(s.splits.test_end)
    dates = pd.DatetimeIndex(ds.dates)
    model: lgb.LGBMRanker | None = None
    parts: list[pd.Series] = []
    for year in range(t0.year, t1.year + 1):
        lo, hi = max(t0, pd.Timestamp(year, 1, 1)), min(t1, pd.Timestamp(year, 12, 31))
        known = (
            np.asarray((dates >= pd.Timestamp(s.splits.train_start)) & (dates + span < lo))
            & ds.y.notna().to_numpy()
        )
        rows = np.asarray((dates >= lo) & (dates <= hi))
        if not rows.any() or len(dates[known].unique()) < 2:
            continue
        model = _fit_on(params, ds, known, span)
        X = ds.X.loc[rows]
        pred = model.predict(X, num_iteration=getattr(model, "best_iteration_", None))
        parts.append(pd.Series(pred, index=X.index, name="score"))
        log.info("Walk-forward %d: fit on %d rows, scored %d", year, int(known.sum()), len(X))
    if model is None:
        raise RuntimeError("No walk-forward year had both training history and test rows.")
    return model, pd.concat(parts)


def _persist_lgbm(s: Settings, run_id: str, art: LGBMArtifacts) -> Path:
    out = _run_dir(s, run_id)
    art.model.booster_.save_model(str(out / "lgbm.txt"))
    (out / "lgbm_params.json").write_text(json.dumps(art.best_params, indent=2, default=str))
    (out / "lgbm_metrics.json").write_text(
        json.dumps({"cv_ic_mean": art.cv_score, **art.test_metrics}, indent=2, default=str)
    )
    (out / "feature_cols.json").write_text(json.dumps(art.feature_cols, indent=2))
    log.info("LightGBM artifacts -> %s", out)
    return out


def _persist_scores(s: Settings, run_id: str, scores: pd.Series) -> Path:
    out = _run_dir(s, run_id)
    frame = scores.reset_index().rename(columns={0: "score"})
    frame["date"] = pd.to_datetime(frame["date"])
    frame.to_parquet(out / "scores_lgbm.parquet", index=False)
    return out / "scores_lgbm.parquet"


def _run_dir(s: Settings, run_id: str) -> Path:
    p = Path(s.project_root) / "runs" / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_lgbm_scores(s: Settings, run_id: str) -> pd.Series:
    """Read back the persisted out-of-sample scores for a run."""
    p = _run_dir(s, run_id) / "scores_lgbm.parquet"
    if not p.exists():
        return pd.Series(dtype=float, name="score")
    frame = pd.read_parquet(p)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.set_index(["date", "symbol"])["score"].rename("score")
