# SPDX-License-Identifier: SUL-1.0
"""Run historical Polars forecasts without a future plan."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd

from falak_ml.forecast import (
    _polars_bands,
    _polars_starts,
    _validation,
    lag_transforms as lt,
    polars_callbacks,
    polars_design,
    polars_group,
    polars_horizon,
    polars_options,
    polars_input,
    polars_scores,
    trial_log,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast.polars_fitted import PolarsFitted

_KEYS = ["unique_id", "ds"]
_SORT = ["origin", "model", "unique_id", "ds"]


@dataclasses.dataclass(frozen=True, eq=False)
class PolarsBacktest:
    """Rolling forecasts and in-sample estimates for each distinct fit."""

    predictions: pl.DataFrame
    fitted: pl.DataFrame

    def fitted_values(
        self,
        *,
        horizon: polars_horizon.Horizon = None,
        levels: abc.Sequence[float] | None = None,
    ) -> pl.DataFrame:
        """Return retained training predictions with optional Gaussian bands.

        Pass a maximum lead or a sequence of exact leads. Bands use each
        fit's training residuals separately by model, series and lead.
        They describe training fit. Use predictions for out-of-sample
        interval evaluation.
        """
        rows = self.fitted.clone()
        if horizon is not None:
            observed = rows["horizon"].unique().sort().to_list()
            leads = polars_horizon.retained_leads(observed, horizon)
            rows = _polars_bands.selected_rows(rows, leads)
        return _polars_bands.gaussian(rows, levels)


def _record(design, predictions):
    """Logs the models with the columns that a trial log reads."""
    columns = ("model", "origin", "y", "prediction")
    rows = pd.DataFrame({name: predictions[name] for name in columns})
    rows = rows.rename(columns={"y": "actual"})
    history = design.panel.frame.select("unique_id", "step", "y")
    data = pd.DataFrame({name: history[name] for name in history.columns})
    options = dict(plan=design.plan, fit_kwargs=design.fit_kwargs)
    trial_log.record("polars", design.models, data, rows, **options)


def rolling_predictions(
    design: polars_design.Design,
    windows: int,
    step: int | None,
    refit: bool | int,
    before_predict: polars_callbacks.Callback | None,
    after_predict: polars_callbacks.Callback | None,
    gap: int = 0,
    *,
    include_reference: bool = False,
    diagnostics: list[pl.DataFrame] | None = None,
) -> tuple[pl.DataFrame, PolarsFitted]:
    """Issue predictions from each origin, then attach released labels."""
    engine = _library("polars")
    if isinstance(refit, bool):
        interval = 1 if refit else None
    else:
        interval = _validation.positive(refit, "refit")
    polars_callbacks.validate(before_predict, after_predict)
    windows = _validation.positive(windows, "windows")
    step = (
        design.plan.horizon - gap
        if step is None
        else _validation.positive(step, "step")
    )
    count = design.panel.count
    last = count - design.plan.horizon
    first = last - (windows - 1) * step
    if first <= 0:
        raise ValueError("Too few timestamps for windows, step and horizon")
    rows = []
    previous = None
    late = _polars_starts.late(design.panel)
    partial = bool(late)
    for index, origin in enumerate(range(first, last + 1, step)):
        if interval is not None and index % interval == 0:
            previous = None
        if previous is None and diagnostics is not None:
            previous = design.fit(origin, retain=True, partial=partial)
            diagnostics.append(
                previous.fitted_values().with_columns(
                    fold_origin=design.panel.instant(origin)
                )
            )
        else:
            previous = design.at(origin, previous, partial=partial)
        rows.append(
            previous.predict(
                before_predict=before_predict, after_predict=after_predict
            )
        )
        if include_reference:
            past = design.panel.frame.filter(
                (engine.col("release") <= origin)
                & (engine.col("step") < origin)
            )
            references = past.group_by("unique_id").agg(
                engine.col("y").sort_by("step").last().alias("reference")
            )
            rows[-1] = rows[-1].join(references, on="unique_id", how="left")
    _polars_starts.report(late, rows)
    predictions = released(design.panel, rows)
    if trial_log.active():
        _record(design, predictions)
    return predictions, previous


def released(
    panel: polars_input.Panel, rows: list[pl.DataFrame]
) -> pl.DataFrame:
    """Attach only labels published by the panel's deployment cutoff."""
    engine = _library("polars")
    actuals = panel.frame.select(
        *_KEYS,
        "available_at",
        engine.when(engine.col("release") <= panel.count)
        .then(engine.col("y"))
        .alias("y"),
    )
    return engine.concat(rows).join(actuals, on=_KEYS).sort(_SORT)


def polars_cv(
    data: polars_input.Source,
    models: polars_options.Models | None = None,
    *,
    horizon: int | abc.Sequence[int],
    windows: int,
    step: int | None = None,
    gap: int = 0,
    refit: bool | int = True,
    before_predict: polars_callbacks.Callback | None = None,
    after_predict: polars_callbacks.Callback | None = None,
    level: float | None = None,
    levels: abc.Sequence[float] | None = None,
    asymmetric: bool = False,
    calibration_window: int | None = None,
    max_history: int | None = None,
    freq: str | int = "D",
    known: abc.Sequence[str] = (),
    date_features: abc.Sequence[str] = (),
    date_encoding: str = "raw",
    date_timezone: str = "UTC",
    known_by_horizon: abc.Mapping[int, abc.Sequence[str]] | None = None,
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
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
    include_reference: bool = False,
    fit_kwargs: polars_options.FitOptions | None = None,
) -> pl.DataFrame | PolarsBacktest:
    """Run rolling-origin forecasts on historical observations.

    Use the same data, models and feature options as fit_polars. Supply
    known covariates on the observed history. There is no final refit
    and future covariate rows are optional.

    Set windows to the number of origins and step to their spacing in
    periods (default largest requested lead). gap adds a nonnegative
    embargo in periods to every lead, so horizon=2 and gap=1 evaluate
    leads 2 and 3. origin remains the first unobserved timestamp. Set
    refit to True, False or a positive interval in windows. Callbacks
    follow PolarsFitted.predict and run before the next recursive step.

    Each refit uses sample_weight on its eligible target rows only.
    Use fit_kwargs for scalar fit options per model, as in fit_polars.
    Use known_by_horizon to select known fields per absolute forecast lead.
    With freeze_scale=True, reuse each fit's scale until the next refit.
    The output matches PolarsRun.backtest. Actuals released at or after
    the first timestamp beyond history are null. Set level to calibrate
    intervals on earlier released errors per series, model and
    lead. calibration_window limits the number of recent errors used.
    Set asymmetric=True to use equal tails of signed residuals.
    Pass levels instead of level for one row per requested coverage target
    in the given order.

    Set include_reference=True to include each series' last observed
    value released strictly before the origin, for direction scoring.
    Set fitted=True to return a PolarsBacktest with predictions and
    training diagnostics. Its fitted frame includes fold_origin for
    each actual fit. Callbacks run only on out-of-sample forecasts.
    """
    if not isinstance(include_reference, bool):
        raise ValueError("include_reference must be a boolean")
    if (
        not isinstance(gap, (int, np.integer))
        or isinstance(gap, (bool, np.timedelta64))
        or gap < 0
    ):
        raise ValueError("gap must be a nonnegative integer")
    if not isinstance(fitted, bool):
        raise ValueError("Expected fitted to be a boolean")
    gap = int(gap)
    coverage = polars_scores.validate(
        level, calibration_window, asymmetric, levels
    )
    design = polars_design.prepare(
        data,
        models,
        horizon,
        freq,
        known,
        past,
        static,
        strategy,
        lags,
        lag_transforms,
        group_lag_transforms,
        groupby,
        time_agg,
        expanding,
        ewm,
        rolling,
        seasonal,
        statistics,
        quantiles,
        offset,
        max_history,
        differences,
        log1p,
        scale,
        boxcox=boxcox,
        season_length=season_length,
        global_transformer=global_transformer,
        target_transforms=target_transforms,
        freeze_scale=freeze_scale,
        date_features=date_features,
        date_encoding=date_encoding,
        date_timezone=date_timezone,
        known_by_horizon=known_by_horizon,
        sample_weight=sample_weight,
        fit_kwargs=fit_kwargs,
        validation_gap=gap,
    )
    diagnostics = [] if fitted else None
    backtest, _ = rolling_predictions(
        design,
        windows,
        step,
        refit,
        before_predict,
        after_predict,
        gap,
        include_reference=include_reference,
        diagnostics=diagnostics,
    )
    if coverage is not None:
        backtest, _ = polars_scores.intervals(
            backtest, backtest.head(0), coverage, calibration_window, asymmetric
        )
    if diagnostics is not None:
        return PolarsBacktest(backtest, _library("polars").concat(diagnostics))
    return backtest
