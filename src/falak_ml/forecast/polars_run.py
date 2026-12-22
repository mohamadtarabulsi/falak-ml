# SPDX-License-Identifier: SUL-1.0
"""Fit panel regressions on Polars data and score released labels."""

from __future__ import annotations

from collections import abc
import copy
import dataclasses
from typing import Any, TYPE_CHECKING

from falak_ml.forecast import (
    _polars_starts,
    _objective,
    _polars_blend,
    _polars_categories,
    _polars_categories_blend,
    _polars_loss,
    lag_transforms as lt,
    polars_callbacks,
    polars_design,
    polars_group,
    polars_options,
    polars_input,
    polars_scores,
)
from falak_ml.forecast.polars_categories import CategoricalPolars
from falak_ml.forecast.polars_cv import rolling_predictions
from falak_ml.forecast.polars_fit import fit_polars
from falak_ml.forecast.polars_fitted import PolarsFitted

if TYPE_CHECKING:
    import polars as pl

__all__ = ["PolarsFitted", "PolarsRun", "fit_polars", "polars_run"]


@dataclasses.dataclass(frozen=True)
class PolarsRun:
    """Completed evaluation with Polars tables and the final fitted models.

    Attributes:
        backtest: Held-out predictions, with unreleased actuals masked.
        future: Predictions starting at the next step.
        leaderboard: Metrics across released origin, series and lead rows.
        fitted: Reusable models for the final origin. Runs with categorical
            fields return a CategoricalPolars that accepts raw labels.
    """

    backtest: pl.DataFrame
    future: pl.DataFrame
    leaderboard: pl.DataFrame
    fitted: PolarsFitted | CategoricalPolars
    _ranking: _objective.PredictorObjective = dataclasses.field(
        default_factory=_objective.PredictorObjective, repr=False
    )
    _schema: _polars_categories.Schema | None = dataclasses.field(
        default=None, repr=False
    )

    _snapshot: PolarsFitted = dataclasses.field(init=False, repr=False)

    load_blend = staticmethod(_polars_categories_blend.load)

    def __post_init__(self) -> None:
        # update() replaces state. Keep the original without copying estimators.
        model = self.fitted if self._schema is None else self.fitted.model
        object.__setattr__(self, "_snapshot", copy.copy(model))

    def blend(
        self,
        *,
        by: abc.Sequence[str] | None = None,
        ensemble_size: int = 16,
        min_samples: int = 3,
        level: float | None = None,
        levels: abc.Sequence[float] | None = None,
        asymmetric: bool = False,
        calibration_window: int | None = None,
    ) -> _polars_blend.PolarsBlend:
        """Learn weights from earlier releases with the run's ranking policy.

        By default each series and lead moves from the panel's weights to
        its own as fast as earlier blends show to be best. Pass
        by=("unique_id", "horizon") for separate weights or by=() for one
        set. Start with equal weights until min_samples outcomes arrive.
        Then select up to ensemble_size models with replacement. Fit bands
        to blend errors. By default errors of other series support those of
        each series and lead. The forecast origin stays fixed even after
        fitted.update(). Categorical runs deploy with the vocabulary of the
        final fit.
        """
        coverage = polars_scores.validate(
            level, calibration_window, asymmetric, levels
        )
        return _polars_blend.fit(
            self.backtest,
            self.future,
            self._snapshot,
            self._ranking,
            by,
            ensemble_size,
            min_samples,
            coverage,
            calibration_window,
            asymmetric,
            self._schema,
        )


def polars_run(
    data: polars_input.Source,
    models: polars_options.Models | None = None,
    *,
    horizon: int | abc.Sequence[int],
    windows: int,
    metric: _objective.Metric = "mae",
    direction: bool = False,
    direction_penalty: float | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    step: int | None = None,
    refit: bool | int = True,
    before_predict: polars_callbacks.Callback | None = None,
    after_predict: polars_callbacks.Callback | None = None,
    level: float | None = None,
    levels: abc.Sequence[float] | None = None,
    asymmetric: bool = False,
    calibration_window: int | None = None,
    max_history: int | None = None,
    keep_last_n: int | None = None,
    freq: str | int = "D",
    known: abc.Sequence[str] = (),
    date_features: abc.Sequence[str] = (),
    date_encoding: str = "raw",
    date_timezone: str = "UTC",
    known_by_horizon: abc.Mapping[int, abc.Sequence[str]] | None = None,
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    max_categories: int = 64,
    strategy: str = "direct",
    lags: abc.Sequence[int] = (1, 7),
    lag_transforms: lt.Requests | None = None,
    group_lag_transforms: polars_group.Requests | None = None,
    groupby: abc.Sequence[str] = (),
    time_agg: str | None = "sum",
    expanding: bool = False,
    ewm: float | None = None,
    rolling: abc.Sequence[int] = (),
    seasonal: abc.Sequence[tuple[int, int]] = (),
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    differences: int | abc.Sequence[int] | str = (),
    log1p: bool = False,
    scale: str | bool = False,
    boxcox: bool = False,
    season_length: int | None = None,
    global_transformer: Any = None,
    target_transforms: abc.Sequence[Any] | None = None,
    freeze_scale: bool = False,
    sample_weight: str | None = None,
    fitted: bool = False,
    fit_kwargs: polars_options.FitOptions | None = None,
) -> PolarsRun:
    """Backtest panel regressions and refit at the next timestamp.

    Use the same inputs and feature options as fit_polars. Set windows to
    the number of historical origins and step to their spacing in periods
    (default last lead). With known covariates, append a full plan with null
    targets for the next horizon. Only labels released strictly before the
    final origin are visible to evaluation. Each overlapping prediction
    contributes once. Set level for intervals calibrated from
    earlier released errors per model, series and lead. calibration_window
    limits the number of recent errors used for each interval.
    Set asymmetric=True to use equal tails of signed residuals.
    Pass levels instead of level for one row per requested coverage target
    in the given order. Scores are then grouped by model and level.

    Rank by metric ("mae", "rmse", "wape", "smape", "balanced" or a
    Ranking). Use direction=True to compare miss rates first or set
    direction_penalty to charge for a miss in units of the chosen metric.
    A nondefault ranking option adds the last released target at issue
    time as reference and reports miss_rate. Set horizon_weight to one
    nonnegative weight per lead through the largest requested horizon.
    Zero excludes that lead from scoring. Only intervals with released
    outcomes and both bounds contribute to weighted interval metrics.

    fitted=True retains predictions for the final fit. keep_last_n limits
    its history and fitted values. Apply sample_weight to training targets
    at each refit. Use fit_kwargs for scalar options as in fit_polars.

    Name string or integer label fields from known, past or static in
    categorical. Each refit learns its own vocabulary from the training rows
    published by that origin, with at most max_categories labels per field.
    Later labels share an unseen indicator until the next refit. The fitted
    model and deployed blends accept the original labels.

    Use known_by_horizon to select known fields per absolute forecast lead.
    With freeze_scale=True, reuse each fit's scale until the next refit.
    By default, refit on every historical origin. Set refit to False to
    train once during validation or to a positive integer to refit every
    such number of origins. Features advance even between fits. Always
    fit a fresh model for the final forecast. before_predict and
    after_predict follow PolarsFitted.predict and run during validation
    and the final forecast. Pass them again on later calls to predict.
    """
    objective = _polars_loss.ranking(
        polars_options.normalize_leads(horizon),
        metric,
        direction,
        direction_penalty,
        horizon_weight,
    )
    rank = objective.track or metric != "mae" or horizon_weight is not None
    coverage = polars_scores.validate(
        level, calibration_window, asymmetric, levels
    )
    options = {
        "freq": freq,
        "known": known,
        "past": past,
        "static": static,
        "strategy": strategy,
        "lags": lags,
        "lag_transforms": lag_transforms,
        "group_lag_transforms": group_lag_transforms,
        "groupby": groupby,
        "time_agg": time_agg,
        "expanding": expanding,
        "ewm": ewm,
        "rolling": rolling,
        "seasonal": seasonal,
        "statistics": statistics,
        "quantiles": quantiles,
        "offset": offset,
        "max_history": max_history,
        "differences": differences,
        "log1p": log1p,
        "scale": scale,
        "boxcox": boxcox,
        "season_length": season_length,
        "global_transformer": global_transformer,
        "target_transforms": target_transforms,
        "freeze_scale": freeze_scale,
        "date_features": date_features,
        "date_encoding": date_encoding,
        "date_timezone": date_timezone,
        "known_by_horizon": known_by_horizon,
        "sample_weight": sample_weight,
        "fit_kwargs": fit_kwargs,
    }
    if categorical:
        design = _polars_categories.Folds(
            data, models, horizon, categorical, max_categories, None, options
        )
    else:
        design = polars_design.prepare(data, models, horizon, **options)
    backtest, _ = rolling_predictions(
        design,
        windows,
        step,
        refit,
        before_predict,
        after_predict,
        include_reference=rank,
    )
    final = _polars_starts.deploy(
        design, retain=fitted, keep_last_n=keep_last_n
    )
    future = final.predict(
        before_predict=before_predict, after_predict=after_predict
    )
    schema = None
    if categorical:
        schema = design.schema
        final = CategoricalPolars(final, schema)
    if coverage is not None:
        backtest, future = polars_scores.intervals(
            backtest, future, coverage, calibration_window, asymmetric
        )
    board = (
        _polars_loss.leaderboard(backtest, objective, design.models)
        if rank
        else polars_scores.scores(backtest)
    )
    return PolarsRun(backtest, future, board, final, objective, schema)
