# SPDX-License-Identifier: SUL-1.0
"""Pooled direct classification forecasts with explicit nominal outcomes."""

from collections import abc

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.forecast import _class_categories as categories
from falak_ml.forecast import _class_lags
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _output
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_window as window
from falak_ml.forecast import _validation
from falak_ml.forecast import classification_design as design
from falak_ml.forecast import classification_metrics as metrics
from falak_ml.forecast import classifier_validation as cv
from falak_ml.forecast import panel
from falak_ml.forecast.classification_metrics import classification_scores
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.regression_cv import _indexed_inputs, _Inputs
from falak_ml.forecast.runner import Run

_Models = abc.Mapping[str, base.BaseEstimator | cv.Validated]
_Classes = abc.Sequence[str | int]


def _planned_features(
    inputs: _Inputs,
    future: pd.DataFrame,
    origin: pd.Timestamp,
    vocabularies: tuple[_ragged.Vocabulary, ...] = (),
) -> None:
    """Checks only requested target-date values, using scored lead numbers."""
    keys = ["unique_id", "ds"]
    grid = future[keys]
    fields = {name for labels in vocabularies for name, _ in labels}
    source = inputs.source
    if fields:
        # Missing rows for excluded leads must not coerce integer IDs to floats.
        source = source.astype(
            {name: object for name in fields if name in source}
        )
    raw = source.reindex(pd.MultiIndex.from_frame(grid)).reset_index(drop=True)
    # A date without selected features may be absent from the source.
    raw[keys] = grid
    categories.encode_future(raw, vocabularies)
    start = 1 + inputs.horizon - grid["ds"].nunique()
    leads = range(start, inputs.horizon + 1)
    bridge = tuple((lead, ()) for lead in range(start, 1))
    values = horizon_features.future(
        raw, grid, inputs.known, bridge + inputs.plan, leads
    )
    if (values["known_at"] >= origin).any():
        raise ValueError("known_at must be strictly before origin")
    future[list(inputs.known)] = values[list(inputs.known)]


def _at_origin(
    source: panel.Panel,
    origin: pd.Timestamp,
    horizon: int,
    max_history: int | None,
    spec: design.Spec,
    inputs: _Inputs,
    roles: window.Roles,
) -> abc.Iterator[pd.DataFrame]:
    """Attaches distributions and hard labels to the scored dates."""
    history, future = source.window(
        origin, horizon, max_history=max_history, include_releases=True
    )
    start = history["ds"].iat[0]
    if start > source.dates[0]:
        # A release outside the rolling window can still block the common
        # published prefix at the earlier origins used for training.
        rows = source.frame
        history.attrs["classification_prior_release"] = rows.loc[
            rows["ds"] < start, "available_at"
        ].max()
    schema = roles.attach(
        history, inputs.source, source.freq, inputs.known, inputs.plan
    )
    history = inputs.training(history, origin)
    if inputs.plan:
        _planned_features(inputs, future, origin)
    grid = _output.annotate(
        future[["unique_id", "ds"]], history, origin, horizon
    )
    labels = np.asarray(spec.classes, dtype=object)
    grid["reference"] = labels[grid["reference"].to_numpy(dtype=int)]
    predictions = design.forecast(history, future, schema, spec, horizon)
    for model, values in predictions.items():
        rows = grid.reset_index(drop=True)
        rows["model"] = model
        rows["prediction"] = labels[values.argmax(axis=1)]
        probabilities = pd.DataFrame(
            values, columns=[f"prob_{label}" for label in spec.classes]
        )
        yield pd.concat([rows, probabilities], axis=1)


def _evaluate(
    data: DataSource,
    models: _Models | None,
    *,
    classes: _Classes,
    horizon: int,
    windows: int,
    freq: str,
    known: tuple[str, ...],
    known_by_horizon: horizon_features.Selection | None,
    static: tuple[str, ...],
    categorical: tuple[str, ...],
    categorical_known: tuple[str, ...],
    categorical_past: tuple[str, ...],
    past: tuple[str, ...],
    sample_weight: str | None,
    lags: tuple[int, ...],
    past_lags: _class_lags.LagMap | None,
    known_lags: _class_lags.LagMap | None,
    calendar: bool,
    step: int | None,
    max_history: int | None,
    live: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encodes labels before validation and joins truth after fitting."""
    raw = read_data(data).reset_index(drop=True)
    codec, frame, known, past = categories.prepare(
        raw.copy(),
        known,
        past,
        categorical_known,
        categorical_past,
        sample_weight,
    )
    features = _class_lags.History.make(
        past, known, past_lags, known_lags, codec
    )
    spec = design.Spec.make(
        classes, models, lags, calendar, sample_weight, features
    )
    horizon = _validation.positive(horizon, "horizon")
    frame["y"] = metrics.encode(frame["y"], spec.classes, future=True)
    columns = _ragged.names(known)
    plan = horizon_features.normalize(
        known_by_horizon, columns, range(1, horizon + 1), "direct"
    )
    source = panel.prepare(frame, freq=freq, known=() if plan else columns)
    inputs = _Inputs(
        _indexed_inputs(frame), columns, plan, sample_weight, horizon
    )
    roles = window.Roles(
        _ragged.names(static), _ragged.names(past), _ragged.names(categorical)
    )
    origins = _output.schedule(source, horizon, windows, step, live)
    rows = [
        table
        for origin in origins
        for table in _at_origin(
            source, origin, horizon, max_history, spec, inputs, roles
        )
    ]
    results = pd.concat(rows, ignore_index=True)
    next_origin = results["origin"] == source.next_date
    past = results[~next_origin]
    if windows:
        truth = source.frame[["unique_id", "ds", "y", "available_at"]]
        past = past.merge(
            truth, on=["unique_id", "ds"], how="left", validate="m:1"
        )
        labels = np.asarray(spec.classes, dtype=object)
        past["actual"] = labels[past.pop("y").to_numpy(dtype=int)]
    return past, results[next_origin].reset_index(drop=True)


def run_classification(
    data: DataSource,
    models: _Models | None = None,
    *,
    classes: _Classes,
    horizon: int,
    windows: int,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    categorical_known: abc.Sequence[str] = (),
    categorical_past: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    lags: abc.Sequence[int] = (1, 2, 7),
    past_lags: _class_lags.LagMap | None = None,
    known_lags: _class_lags.LagMap | None = None,
    calendar: bool = True,
    step: int | None = None,
    max_history: int | None = None,
) -> Run:
    """Backtests and refits direct multiclass forecasts at each origin.

    Args:
        data: Regular panel with ds, y and optional unique_id, available_at,
            known_at and numeric covariates. Use blank y for future rows.
        models: Named probability classifiers or validated_classifier recipes.
            Defaults to a deterministic extra-trees classifier.
        classes: Fixed ordered vocabulary of text labels or integers.
        horizon: Number of future periods to forecast directly.
        windows: Number of historical forecast origins.
        freq: Pandas frequency of the panel.
        known: Numeric covariates with publication times in known_at.
        known_by_horizon: Scheduled inputs by scored lead. Unspecified leads
            use all known columns. An empty subset needs no future row.
        static: Numeric metadata that stays fixed within each series.
        categorical: Fixed string or integer metadata to one-hot encode.
        categorical_known: Scheduled string or integer features with known_at.
        categorical_past: String or integer measurements from released rows.
        past: Numeric measurements released with the label. By default,
            each example uses the latest common published value.
        sample_weight: Name of the training target's nonnegative weight.
            Each estimator must support sample_weight. Scores are unweighted.
        lags: Distinct positive lags from the last published label, starting
            at one for that label.
        past_lags: One-based historical offsets per past column, default (1,).
        known_lags: Additional historical offsets per known column.
        calendar: Include calendar features for the target date.
        step: Distance between test origins. Defaults to horizon.
        max_history: Maximum number of published periods per series.

    Returns:
        Historical rows with actuals, scores ordered by log loss then Brier
        score, and next-horizon predictions with one prob_<label> per class.

    Raises:
        ValueError: For invalid inputs, unavailable covariates, too few
            training examples or invalid probabilities.
    """
    past, future = _evaluate(
        data,
        models,
        classes=classes,
        horizon=horizon,
        windows=_validation.positive(windows, "windows"),
        freq=freq,
        known=known,
        known_by_horizon=known_by_horizon,
        static=static,
        categorical=categorical,
        categorical_known=categorical_known,
        categorical_past=categorical_past,
        past=past,
        sample_weight=sample_weight,
        lags=lags,
        past_lags=past_lags,
        known_lags=known_lags,
        calendar=calendar,
        step=step,
        max_history=max_history,
        live=True,
    )
    scores = classification_scores(past).sort_values(
        ["log_loss", "brier"], ignore_index=True
    )
    return Run(past, scores, future)


def backtest_classification(
    data: DataSource,
    models: _Models | None = None,
    *,
    classes: _Classes,
    horizon: int,
    windows: int,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    categorical_known: abc.Sequence[str] = (),
    categorical_past: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    lags: abc.Sequence[int] = (1, 2, 7),
    past_lags: _class_lags.LagMap | None = None,
    known_lags: _class_lags.LagMap | None = None,
    calendar: bool = True,
    step: int | None = None,
    max_history: int | None = None,
) -> pd.DataFrame:
    """Returns only the historical rows of run_classification.

    Arguments match run_classification. No covariates beyond the last
    observed date are required. Each origin is refitted independently.
    """
    past, _ = _evaluate(
        data,
        models,
        classes=classes,
        horizon=horizon,
        windows=_validation.positive(windows, "windows"),
        freq=freq,
        known=known,
        known_by_horizon=known_by_horizon,
        static=static,
        categorical=categorical,
        categorical_known=categorical_known,
        categorical_past=categorical_past,
        past=past,
        sample_weight=sample_weight,
        lags=lags,
        past_lags=past_lags,
        known_lags=known_lags,
        calendar=calendar,
        step=step,
        max_history=max_history,
        live=False,
    )
    return past


def predict_proba(
    data: DataSource,
    models: _Models | None = None,
    *,
    classes: _Classes,
    horizon: int,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    categorical_known: abc.Sequence[str] = (),
    categorical_past: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    lags: abc.Sequence[int] = (1, 2, 7),
    past_lags: _class_lags.LagMap | None = None,
    known_lags: _class_lags.LagMap | None = None,
    calendar: bool = True,
    max_history: int | None = None,
) -> pd.DataFrame:
    """Returns only the next-horizon predictions of run_classification.

    Arguments match run_classification except for windows and step. The
    prediction is the most probable class, taking the first class on ties.
    """
    _, future = _evaluate(
        data,
        models,
        classes=classes,
        horizon=horizon,
        windows=0,
        freq=freq,
        known=known,
        known_by_horizon=known_by_horizon,
        static=static,
        categorical=categorical,
        categorical_known=categorical_known,
        categorical_past=categorical_past,
        past=past,
        sample_weight=sample_weight,
        lags=lags,
        past_lags=past_lags,
        known_lags=known_lags,
        calendar=calendar,
        step=None,
        max_history=max_history,
        live=True,
    )
    return future
