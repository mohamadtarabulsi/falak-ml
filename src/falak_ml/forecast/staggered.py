# SPDX-License-Identifier: SUL-1.0
"""Pools released histories when series stop on different dates."""

from collections import abc
import dataclasses
import functools
import itertools

import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _origins
from falak_ml.forecast import _plan_rows
from falak_ml.forecast import _refit_schedule
from falak_ml.forecast import _ragged
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _side_by_side
from falak_ml.forecast import _staggered_training as training_grids
from falak_ml.forecast import _validation
from falak_ml.forecast import _versions
from falak_ml.forecast._ragged import checked_history
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.neural import _Neural, _backend
from falak_ml.forecast.panel import _calendar, _normalize
from falak_ml.forecast.regression import _Regression, regression

_KEYS = ["unique_id", "ds"]


def _features(frame, schema, schedule, horizon, windows, future):
    """Builds a target-free table for recursive bridges and future dates."""
    cols = [*_KEYS, *schema.known, "known_at"]
    if future is None:
        if schema.known and not windows:
            raise _row_errors.absent(schema.known)
        return frame[cols] if schema.known else None
    source = read_data(future).reset_index(drop=True)
    if "y" in source:
        raise ValueError("Expected future columns without y")
    expected = pd.MultiIndex.from_tuples(
        [
            (key, date)
            for key, start in zip(
                schedule["unique_id"], schedule["origin"], strict=True
            )
            for date in _calendar(start, horizon, schema.freq)
        ],
        names=_KEYS,
    )
    grid = expected.to_frame(index=False)
    source = _plan_rows.needed(source, grid)
    known = () if schema.known_by_horizon else schema.known
    extra = _normalize(source.assign(y=0.0), known)
    if not expected.equals(
        pd.MultiIndex.from_frame(extra.sort_values(_KEYS)[_KEYS])
    ):
        raise _row_errors.mismatch(extra, grid, "forecast.future_frame")
    if not schema.known:
        return None
    if schema.known_by_horizon:
        # The fitted model validates selected values at each ID's issue date.
        for name in (*schema.known, "known_at"):
            if name in source:
                extra[name] = source[name]
        return extra.drop(columns="y")
    return pd.concat([frame[cols], extra[cols]], ignore_index=True)


def _predict_date(
    frame, schema, requests, model, horizon, features, sample_weight, cadence
):
    """Fits at one origin and advances each ID from its last released row."""
    origin = requests["origin"].iloc[0]
    errors.window(origin)
    width = (
        model.context + model.block_size
        if isinstance(model, _Neural)
        else model.spec.width
    )
    history, fields = training_grids.prefix(frame, schema, origin, width)
    latest = history.drop_duplicates("unique_id", keep="last").set_index(
        "unique_id"
    )
    targets = requests.set_index("unique_id")["n_train"]
    if not targets.index.isin(latest.index).all():
        raise ValueError(
            f"Insufficient released history at {origin} for model lags"
        )
    if isinstance(model, _Regression):
        history, fields = input_scales.prepare(model, history, fields)
    bridges = targets - latest.loc[targets.index, "n_train"]
    if isinstance(model, _Neural):
        yield from training_grids.neural(
            history,
            fields,
            latest,
            bridges,
            model,
            horizon,
            features,
            _backend(),
            cadence,
            sample_weight,
        )
        return
    for gap, predictor in training_grids.fit_pools(
        history,
        fields,
        schema,
        latest,
        bridges,
        model,
        horizon,
        sample_weight,
        cadence,
    ):
        future = None
        if features is not None:
            future = predictor.make_future_dataframe().merge(
                features, on=_KEYS, how="left", validate="1:1"
            )
        yield _forecast(predictor, gap, future, origin, latest)


def _forecast(predictor, gap, future, origin, latest):
    """Reports only issued forecasts, relative to the actual issue date."""
    values = predictor.predict(future=future)
    result = values[values["ds"] >= origin].copy()
    result["origin"] = origin
    result["horizon"] -= gap
    result["bridge"] = gap
    result["train_end"] = result["unique_id"].map(latest["ds"])
    result["n_train"] = result["unique_id"].map(latest["n_train"])
    return result


def _predict_dates(
    frame,
    versions,
    schema,
    dates,
    model,
    horizon,
    features,
    sample_weight,
    refit,
):
    """Forecasts from consecutive origins that can share fitted models."""
    cadence = _refit_schedule.Schedule(refit)
    parts = []
    for requests in dates:
        cadence.start()
        origin = requests["origin"].iloc[0]
        parts.extend(
            _predict_date(
                _versions.asof(versions, frame, origin),
                schema,
                requests,
                model,
                horizon,
                _versions.asof(versions, features, origin),
                sample_weight,
                cadence,
            )
        )
    return parts


def _recipe(model) -> _Regression | _Neural:
    """Returns a recipe that can forecast from each series' own endpoint."""
    if model is None:
        return regression()
    if not isinstance(model, (_Regression, _Neural)):
        raise TypeError(
            "Expected a forecast.regression or forecast.neural model"
        )
    if isinstance(model, _Neural) and model.output_chunk_shift:
        raise ValueError(
            "Staggered forecasts cannot use neural output_chunk_shift"
        )
    return model


def plan(
    data,
    model,
    horizon,
    freq,
    known,
    static,
    categorical,
    past,
    *,
    future=None,
    sample_weight=None,
    known_by_horizon=None,
    windows=0,
    step=None,
    cutoffs=None,
    refit=True,
) -> _side_by_side.Plan:
    """Splits all forecasts into calls that do not depend on each other."""
    model = _recipe(model)
    if isinstance(model, _Neural):
        known = tuple(sorted(_ragged.names(known)))
    horizon = _validation.positive(horizon, "horizon")
    step = horizon if step is None else _validation.positive(step, "step")
    source, versions = _versions.split(
        read_data(data).reset_index(drop=True),
        _ragged.names(known),
        _ragged.released(past, sample_weight),
    )
    frame, schema = checked_history(
        source,
        freq,
        known,
        static,
        categorical,
        past,
        sample_weight=sample_weight,
    )
    selection = horizon_features.normalize(
        known_by_horizon,
        schema.known,
        range(1, horizon + 1),
        "neural" if isinstance(model, _Neural) else model.strategy,
    )
    schema = dataclasses.replace(schema, known_by_horizon=selection)
    schedule = _origins.schedule(frame, horizon, windows, step, cutoffs)
    features = _features(frame, schema, schedule, horizon, windows, future)
    if isinstance(model, _Regression):
        # Every origin shares the columns picked before the first one.
        first = schedule["origin"].min()
        released = _versions.asof(versions, frame, first)
        released = released[released["released_at"] < first]
        names = input_scales.choose(model, released, schema)
        model = dataclasses.replace(model, scale_inputs=names)
    dates = [requests for _, requests in schedule.groupby("origin")]
    calls = [
        functools.partial(
            _predict_dates,
            frame,
            versions,
            schema,
            block,
            model,
            horizon,
            features,
            sample_weight,
            refit,
        )
        for block in _refit_schedule.blocks(dates, refit)
    ]
    label = model.architecture if isinstance(model, _Neural) else "regression"
    return _side_by_side.Plan(
        calls, functools.partial(_finish, frame, versions, label, windows)
    )


def _finish(frame, versions, label, windows, results):
    """Joins the forecasts and attaches realized labels after scoring."""
    result = pd.concat(itertools.chain(*results), ignore_index=True)
    result["model"] = label
    if windows:
        actuals = _versions.actuals(versions, frame).rename(
            columns={"y": "actual"}
        )
        result = result.merge(actuals, on=_KEYS, how="left", validate="m:1")
    return result.sort_values(["origin", *_KEYS], ignore_index=True)


def predict_staggered(
    data: DataSource,
    model: _Regression | _Neural | None = None,
    *,
    horizon: int = 1,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    known_by_horizon: horizon_features.Selection | None = None,
    future: DataSource | None = None,
) -> pd.DataFrame:
    """Forecasts beyond each series' own endpoint using pooled training.

    Args:
        data: Regular per-ID histories with ds, y, optional unique_id and
            optional available_at. Publication defaults to one nanosecond
            before the next period. Series can start and finish independently.
            A date may have several rows, one per published version, told
            apart by available_at for y and by known_at for known features.
        model: A regression, lag_regression or neural recipe. Scaled ridge
            is the default. Each issue date has a separate pooled fit.
        horizon: Positive number of future periods per series.
        freq: Single pandas frequency for all histories.
        known: Numeric target-date features with a known_at timestamp.
        static: Numeric attributes fixed within each ID.
        categorical: String or integer attributes fixed within each ID.
        past: Numeric observations released alongside y. For multiple
            steps including delays, use direct or stacked regression or a
            neural model.
        sample_weight: Optional column of nonnegative weights on targets.
        known_by_horizon: Known columns for selected issue-relative horizons
            of a direct or stacked regression. Other horizons use all known.
        future: One row per ID and forecast date, without y. Required with
            known features. Include known_at strictly before each ID's origin.

    Returns:
        Point forecasts with per-ID training length, last released date,
        reference value and number of unscored periods bridged.

    Raises:
        ValueError: For invalid inputs or too few eligible training rows.
        TypeError: For invalid model or column specifications.
    """
    return plan(
        data,
        model,
        horizon,
        freq,
        known,
        static,
        categorical,
        past,
        future=future,
        sample_weight=sample_weight,
        known_by_horizon=known_by_horizon,
    ).run()


def backtest_staggered(
    data: DataSource,
    model: _Regression | _Neural | None = None,
    *,
    horizon: int = 1,
    windows: int | None = None,
    cutoffs: _origins.Cutoffs | None = None,
    refit: bool | int = True,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    known_by_horizon: horizon_features.Selection | None = None,
) -> pd.DataFrame:
    """Backtests pooled forecasts at selected dates or rolling origins.

    Uses the history and feature conventions of predict_staggered. Every
    forecast reads the newest version of each row published before its own
    origin, and is scored against the newest version of all. Each ID
    contributes three horizons by default, spaced horizon periods apart.
    Supply cutoffs in place of windows and step to specify first forecast
    dates for all series or a unique_id and origin table for individual IDs.
    Set refit=False to fit once, or an integer to refit every N distinct
    origins. Released history still advances before each forecast.
    The returned forecasts include actual and available_at for evaluation
    with scores or release-aware downstream processing.
    """
    return plan(
        data,
        model,
        horizon,
        freq,
        known,
        static,
        categorical,
        past,
        windows=_origins.windows(windows, step, cutoffs),
        cutoffs=cutoffs,
        refit=refit,
        step=step,
        sample_weight=sample_weight,
        known_by_horizon=known_by_horizon,
    ).run()
