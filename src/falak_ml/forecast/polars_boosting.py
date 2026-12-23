# SPDX-License-Identifier: SUL-1.0
"""Stop native boosting rounds together across rolling Polars forecasts."""

from __future__ import annotations

from collections import abc
import dataclasses
import inspect
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.forecast import (
    _polars_starts,
    _boosting_engines as engines,
    _boosting_rounds,
    _boosting_score,
    _lead_weights,
    _boosting_stages,
    _validation,
    polars_design,
    polars_input,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_fitted import PolarsFitted
from falak_ml.forecast.polars_fit import fit_polars

if TYPE_CHECKING:
    import polars as pl


@dataclasses.dataclass(frozen=True, eq=False)
class PolarsBoostingCV:
    """A final refit and the out-of-time evidence used to choose its length.

    Attributes:
        fitted: Polars forecasting model trained through the last origin.
        best_iteration: One-based number of boosting rounds used by the refit.
        history: Mean validation scores for every evaluation.
        folds: Per-origin scores and counts for each evaluation.
        stage_predictions: Held-out predictions with iteration if requested.
        validation_predictions: Scored out-of-time forecasts at the chosen
            iteration, before the full-history refit.
    """

    fitted: PolarsFitted
    best_iteration: int
    history: pl.DataFrame
    folds: pl.DataFrame
    validation_predictions: pl.DataFrame
    stage_predictions: pl.DataFrame | None = None

    def predict(
        self,
        future: polars_input.Source | None = None,
        **options: Any,
    ) -> pl.DataFrame:
        """Forecast with the final refit using PolarsFitted.predict options."""
        return self.fitted.predict(future, **options)


@dataclasses.dataclass(frozen=True)
class _Numeric:
    """Polars already encodes all features into a numeric matrix."""

    engine: str

    @property
    def categorical(self) -> list[str]:
        """Keep the matrix entirely numeric."""
        return []

    def frame(self, design: np.ndarray) -> np.ndarray:
        """Preserve feature order and avoid recoding each round."""
        return design


class _Stage(base.BaseEstimator):
    """Cloneable adapter for one incremental booster per training batch."""

    def __init__(self, options: engines.Settings, rounds: int = 0):
        self.options = options
        self.rounds = rounds

    def fit(self, features, target, sample_weight=None):
        """Initialize a fold, or train all selected rounds for the refit."""
        # pylint: disable=protected-access
        self.tree_ = _boosting_rounds._tree(
            engines.Rows(features, target, sample_weight),
            _Numeric(self.options.engine),
            self.options,
        )
        if self.rounds:
            for iteration in range(1, self.rounds + 1):
                self.tree_.advance(iteration)
            self.tree_.finish()
        return self

    def predict(self, features):
        """Evaluate the current round without updating the training matrix."""
        return self.tree_.predict(features)


def _outcomes(design: polars_design.Design, origin: int) -> pl.DataFrame:
    """Match the final scoring cutoff and each issue's direction reference."""
    lib = _library("polars")
    frame = design.panel.frame
    references = (
        frame.filter(
            (lib.col("release") <= origin) & (lib.col("step") < origin)
        )
        .group_by("unique_id")
        .agg(lib.col("y").sort_by("step").last().alias("reference"))
    )
    columns = ["unique_id", "ds", "available_at", lib.col("y").alias("actual")]
    eligible = (
        (lib.col("step") >= origin)
        & (lib.col("step") < origin + design.plan.horizon)
        & (lib.col("release") <= design.panel.count)
    )
    if design.sample_weight is not None:
        weight = lib.col(design.sample_weight)
        columns.append(weight.alias("sample_weight"))
        eligible &= weight > 0
    return (
        frame.filter(eligible)
        .select(*columns)
        .join(references, on="unique_id", how="left")
    )


@dataclasses.dataclass(frozen=True, eq=False)
class _Fold:
    """Maintain fitted lag state and a fixed set of eligible labels."""

    fitted: PolarsFitted
    outcomes: pl.DataFrame

    def advance(self, iteration: int) -> None:
        """Grow one tree per estimator."""
        for estimators in self.fitted.estimators.values():
            for estimator in estimators.values():
                estimator.tree_.advance(iteration)

    def evaluate(
        self, iteration: int, plan: _boosting_stages.Policy
    ) -> tuple[dict, pl.DataFrame]:
        """Score the current set of multi-step forecasts."""
        objective = plan.objective
        rows = (
            self.fitted.predict()
            .join(self.outcomes, on=["unique_id", "ds"], how="inner")
            .sort("unique_id", "horizon")
        )
        if objective.horizon_weight is not None:
            active = [
                lead
                for lead, weight in enumerate(objective.horizon_weight, 1)
                if weight > 0
            ]
            rows = rows.filter(_library("polars").col("horizon").is_in(active))
        if rows.is_empty():
            raise ValueError("Each window needs released positive-weight rows")
        if rows["reference"].null_count():
            raise ValueError("Each series needs a released reference value")
        # Only a window's scoring vectors enter the shared pandas metrics.
        names = [
            "unique_id",
            "ds",
            "horizon",
            "prediction",
            "reference",
            "actual",
        ]
        if "sample_weight" in rows.columns:
            names.append("sample_weight")
        scores = _boosting_score.measure(
            pd.DataFrame({key: rows[key].to_numpy() for key in names}),
            objective,
            plan.custom,
        )
        scores.update(
            iteration=iteration,
            validation_rows=rows.height,
        )
        return scores, rows


def _select(
    design: polars_design.Design,
    origins: range,
    options: engines.Settings,
    plan: _boosting_stages.Policy,
) -> tuple[int, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame | None]:
    """Retain the earliest best round and discard fold learners before refit."""
    lib = _library("polars")
    late = _polars_starts.late(design.panel)
    folds = [
        _Fold(design.fit(origin, partial=bool(late)), _outcomes(design, origin))
        for origin in origins
    ]
    # pylint: disable-next=protected-access
    _polars_starts.report(late, [f.fitted._state.features for f in folds])
    selected, history, details, predictions, retained = _boosting_stages.search(
        folds, options, plan
    )
    # Preserve the native timestamp precision, including nanosecond calendars.
    issues = lib.concat([rows["origin"].head(1) for rows in predictions])
    return (
        selected,
        lib.DataFrame(history),
        lib.DataFrame(details).with_columns(
            lib.concat([issues] * len(history))
        ),
        lib.concat(predictions).sort("origin", "unique_id", "horizon"),
        (
            lib.concat(
                [
                    frame.with_columns(lib.lit(i).alias("iteration"))
                    for i, frame in retained
                ]
            )
            if retained
            else None
        ),
    )


def fit_polars_boosted_cv(
    data: polars_input.Source,
    engine: str = "lightgbm",
    *,
    windows: int,
    horizon: int | abc.Sequence[int] = 1,
    step: int | None = None,
    rounds: int = 100,
    patience: int = 10,
    depth: int = 6,
    learning_rate: float = 0.05,
    seed: int = 0,
    params: abc.Mapping[str, Any] | None = None,
    metric: _boosting_stages.Metric = "mae",
    series_metric: _boosting_stages.SeriesMetric | None = None,
    direction: bool = False,
    direction_penalty: float | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    fold_weight: abc.Sequence[float] | None = None,
    eval_every: int = 1,
    min_delta: float = 0.0,
    on_round: _boosting_stages.Callback | None = None,
    keep_predictions: bool = False,
    **features: Any,
) -> PolarsBoostingCV:
    """Choose a common tree count across rolling Polars forecast windows.

    Args:
        data: Panel or file accepted by fit_polars.
        engine: Optional installed lightgbm or xgboost backend.
        windows: Positive number of complete validation windows.
        horizon: Number of leads or increasing direct forecast leads.
        step: Origin spacing, defaulting to the maximum lead.
        rounds: Maximum number of boosting rounds.
        patience: Number of consecutive evaluations without improvement.
        depth: Maximum tree depth, from one through twelve.
        learning_rate: Positive learning rate at most one.
        seed: Nonnegative random seed below 2**31.
        params: More training parameters by the names of the engine, such as
            {"num_leaves": 63, "min_data_in_leaf": 20}. They replace the
            defaults of Falak ML, depth and learning_rate included.
        metric: MAE, sMAPE, balanced, Ranking or a callable accepting
            (actual, prediction, weight) and returning a finite loss.
        series_metric: Minimize 'rmse', 'mape' or a series-aware callback
            receiving actual, prediction, ID and date vectors, plus optional
            weight_series. Leave metric and direction options at defaults.
        fold_weight: Relative importance by validation window, oldest first.
        eval_every: Check scores at this interval and at the final round.
        min_delta: Minimum absolute loss reduction to replace the best score.
        on_round: Receive each evaluation dict. Return False to stop.
        keep_predictions: Retain forecasts at every evaluated round.
        direction: Prioritize direction misses, breaking ties by value error.
        direction_penalty: Add this cost per wrong direction to value loss.
        horizon_weight: Nonnegative weights through the maximum lead.
        **features: Additional fit_polars options except models and fit_kwargs.
            Sample weights affect training and validation. Fitted diagnostics
            and retained history limits apply to the final refit only.

    Returns:
        Validation traces, selected out-of-time predictions and a fresh refit
        on all training rows released before the deployment origin.
    """
    if engine not in ("lightgbm", "xgboost"):
        raise ValueError("Expected lightgbm or xgboost")
    options = engines.Settings(
        engine, rounds, patience, depth, learning_rate, seed, params=params
    )
    windows = _validation.positive(windows, "windows")
    arguments = inspect.signature(fit_polars).bind(
        data, {engine: _Stage(options)}, horizon=horizon, **features
    )
    arguments.apply_defaults()
    inputs = arguments.arguments
    retain = inputs.pop("fitted")
    keep_last_n = inputs.pop("keep_last_n")
    short = inputs.pop("short")
    if inputs.pop("fit_kwargs") is not None:
        raise ValueError("Synchronized boosting does not support fit_kwargs")
    design = polars_design.prepare(**inputs)
    width = design.plan.horizon
    plan = _boosting_stages.policy(
        windows=windows,
        fold_weight=fold_weight,
        eval_every=eval_every,
        min_delta=min_delta,
        on_round=on_round,
        keep_predictions=keep_predictions,
        metric=metric,
        series_metric=series_metric,
        direction=direction,
        direction_penalty=direction_penalty,
        horizon_weight=_lead_weights.validate(horizon_weight, width),
    )
    stride = width if step is None else _validation.positive(step, "step")
    last = design.panel.count - width
    first = last - (windows - 1) * stride
    if first <= 0:
        raise ValueError("Too few timestamps for windows, step and horizon")
    selected, history, folds, predictions, retained = _select(
        design, range(first, last + 1, stride), options, plan
    )
    final = dataclasses.replace(
        design, models={engine: _Stage(options, selected)}
    )
    fitted = _polars_starts.deploy(
        final, short, retain=retain, keep_last_n=keep_last_n
    )
    return PolarsBoostingCV(
        fitted, selected, history, folds, predictions, retained
    )
