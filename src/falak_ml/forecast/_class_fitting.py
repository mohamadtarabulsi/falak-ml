# SPDX-License-Identifier: SUL-1.0
"""Fits direct and conditional classifier heads on released data."""

from collections import abc
import numbers

import numpy as np
import pandas as pd
from sklearn import linear_model

from falak_ml.forecast import _class_categories as categories
from falak_ml.forecast import _class_chain as paths
from falak_ml.forecast import _class_lags
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _output
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_window as window
from falak_ml.forecast import _validation
from falak_ml.forecast import classification_design as design
from falak_ml.forecast import classification_metrics as metrics
from falak_ml.forecast import panel
from falak_ml.forecast.data import read_data
from falak_ml.forecast.regression_cv import _indexed_inputs, _Inputs


def _fit(
    source: panel.Panel,
    origin: pd.Timestamp,
    max_history: int | None,
    spec: design.Spec,
    inputs: _Inputs,
    roles: window.Roles,
    chain: bool,
    regularization: float,
) -> paths.Snapshot:
    """Attaches only values available in each origin's released prefix."""
    horizon = inputs.horizon
    history, future = source.window(
        origin, horizon, max_history=max_history, include_releases=True
    )
    start = history["ds"].iat[0]
    if start > source.dates[0]:
        rows = source.frame
        history.attrs["classification_prior_release"] = rows.loc[
            rows["ds"] < start, "available_at"
        ].max()
    schema = roles.attach(
        history, inputs.source, source.freq, inputs.known, inputs.plan
    )
    history = inputs.training(history, origin)
    heads = paths.fit_heads(
        history, future, schema, spec, horizon, chain, regularization
    )
    grid = _output.annotate(
        future[["unique_id", "ds"]], history, origin, horizon
    )
    first = grid.iloc[::horizon]
    return paths.Snapshot(
        classes=spec.classes,
        ids=tuple(first["unique_id"]),
        reference=tuple(map(int, first["reference"])),
        dates=tuple(grid["ds"].iloc[:horizon]),
        train_end=grid["train_end"].iat[0],
        bridge=int(grid["bridge"].iat[0]),
        n_train=int(grid["n_train"].iat[0]),
        chain=chain,
        heads=heads,
    )


def _snapshots(
    data,
    classes,
    horizon,
    freq,
    known,
    known_by_horizon,
    static,
    categorical,
    categorical_known,
    categorical_past,
    past,
    sample_weight,
    lags,
    past_lags,
    known_lags,
    calendar,
    max_history,
    chain,
    inverse_penalty,
    estimator,
    windows,
    step,
) -> abc.Iterator[tuple]:
    """Builds the shared calendar and retains origin-specific training masks."""
    if not isinstance(chain, bool):
        raise ValueError("chain must be boolean")
    if (
        not isinstance(inverse_penalty, numbers.Real)
        or isinstance(inverse_penalty, bool)
        or not np.isfinite(float(inverse_penalty))
        or inverse_penalty <= 0
    ):
        raise ValueError("inverse_penalty must be finite and positive")
    if estimator is not None and inverse_penalty != 1.0:
        raise ValueError(
            "inverse_penalty applies only to the default logistic model"
        )
    raw = read_data(data).reset_index(drop=True)
    codec, frame, known, past = categories.prepare(
        raw.copy(),
        known,
        past,
        categorical_known,
        categorical_past,
        sample_weight,
    )
    spec = design.Spec.make(
        classes,
        (
            {"logistic": linear_model.LogisticRegression()}
            if estimator is None
            else {"custom": estimator}
        ),
        lags,
        calendar,
        sample_weight,
        _class_lags.History.make(past, known, past_lags, known_lags, codec),
    )
    horizon = _validation.positive(horizon, "horizon")
    frame["y"] = metrics.encode(frame["y"], spec.classes, future=True)
    columns = _ragged.names(known)
    plan = horizon_features.normalize(
        known_by_horizon, columns, range(1, horizon + 1), "direct"
    )
    # At fit time, validate historical planned values only. Live scenarios
    # arrive separately and may differ between calls to predict_proba.
    source = panel.prepare(frame, freq=freq)
    if columns and not plan:
        plan = ((1, columns),)
    inputs = _Inputs(
        _indexed_inputs(frame), columns, plan, sample_weight, horizon
    )
    roles = window.Roles(
        _ragged.names(static), _ragged.names(past), _ragged.names(categorical)
    )
    scenarios = _indexed_inputs(raw) if codec.known else inputs.source
    for origin in _output.schedule(source, horizon, windows, step, not windows):
        yield (
            _fit(
                source,
                origin,
                max_history,
                spec,
                inputs,
                roles,
                chain,
                float(inverse_penalty),
            ),
            scenarios,
            source.frame,
        )
