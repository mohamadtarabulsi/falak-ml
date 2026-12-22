# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4,
# timeseries/models/autogluon_tabular/mlforecast.py,
# _remove_short_ts_and_generate_fallback_forecast. Changes include checking
# feature width and forecast leads, validating releases before splitting,
# and exposing the method used on every forecast row.
"""Forecast a panel even when some items have too little lag context."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _ragged, _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.fitted import fit_regression
from falak_ml.forecast.panel import _calendar, _series_ids
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.transforms import _Transform


def _requirements(model, horizon, past):
    """Returns the row counts needed for prediction and full-lead training."""
    loss = 0
    if isinstance(model, _Transform):
        if model.lags is None or model.selector is not None:
            raise ValueError("Use fixed differences for short-item routing")
        loss = sum(model.lags)
        model = model.model
    if not isinstance(model, _Regression):
        raise TypeError("Expected a forecast.regression model")
    if past and model.strategy == "recursive" and horizon > 1:
        raise ValueError("Use direct or stacked for multistep past features")
    width = loss + model.spec.width
    return width, width + (1 if model.strategy == "recursive" else horizon)


def _fallback(item, history, dates, season):
    """Repeats the last complete season, or just the latest observation."""
    values = history["y"].to_numpy()
    seasonal = season > 1 and len(values) >= season
    return pd.DataFrame(
        {
            "unique_id": item,
            "ds": dates,
            "origin": dates[0],
            "horizon": np.arange(1, len(dates) + 1, dtype=np.int64),
            "reference": values[-1],
            "prediction": np.resize(
                values[-season if seasonal else -1 :], len(dates)
            ),
            "route": "seasonal_naive" if seasonal else "naive",
        }
    )


def _covariates(schema, future, items, dates):
    """Checks the entire future grid, including items using a baseline."""
    if future is None:
        if schema.known:
            raise ValueError("Provide future rows for known features")
        return None
    expected = pd.MultiIndex.from_product(
        (items, dates), names=["unique_id", "ds"]
    ).to_frame(index=False)
    checked = schema.future(future, expected, dates[0])
    return checked.drop(columns="y") if schema.known else None


def forecast_with_short_items(
    data: DataSource,
    model: _Regression | _Transform,
    *,
    horizon: int,
    season: int = 1,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    future: DataSource | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
) -> pd.DataFrame:
    """Fits a pooled regression and keeps items with too little history.

    Args:
        data: Histories ending together, as for fit_regression.
        model: A regression, optionally transformed with fixed differences.
        horizon: Number of future periods to predict for every item.
        season: Cycle length for seasonal naive forecasts on short items.
        freq: Common calendar frequency.
        known: Numeric features known in advance.
        future: Keys and known features for all items, with known_at.
        static: Numeric features constant within an item.
        categorical: Categorical features constant within an item.
        past: Numeric historical features with the target's release time.

    Returns:
        A forecast table with an additional route column. An item with enough
        lag context can use the shared fit without contributing training rows.
        If even the longest series cannot train the required leads, all items
        use baselines. Release, data and fitting errors propagate to the caller.
    """
    horizon = _validation.positive(horizon, "horizon")
    season = _validation.positive(season, "season")
    source = read_data(data).reset_index(drop=True)
    schema = _ragged.Schema(
        freq,
        _ragged.names(known),
        _ragged.names(static),
        _ragged.names(past),
        _ragged.vocabulary(source, categorical),
    )
    required, train = _requirements(model, horizon, schema.past)
    frame = schema.history(source)
    dates = _calendar(frame["ds"].max(), horizon + 1, freq)[1:]
    ts_lengths = frame.groupby("unique_id").size()
    covariates = _covariates(schema, future, ts_lengths.index, dates)
    short_series = ts_lengths.index[ts_lengths < required]
    if ts_lengths.max() < train:
        short_series = ts_lengths.index

    forecasts = []
    if len(short_series) > 0:
        data_short = frame.loc[frame["unique_id"].isin(short_series)]
        for item, history in data_short.groupby("unique_id"):
            forecasts.append(_fallback(item, history, dates, season))
    if len(short_series) < len(ts_lengths):
        source["unique_id"] = _series_ids(source)
        data_long = source.loc[~source["unique_id"].isin(short_series)]
        if covariates is not None:
            covariates = covariates.loc[
                ~covariates["unique_id"].isin(short_series)
            ].reset_index(drop=True)
        fitted = fit_regression(
            data_long,
            model,
            horizon=horizon,
            freq=freq,
            known=schema.known,
            static=schema.static,
            categorical=categorical,
            past=schema.past,
        )
        forecasts.append(
            fitted.predict(future=covariates).assign(route="regression")
        )
    return pd.concat(forecasts).sort_values(
        ["unique_id", "ds"], ignore_index=True
    )
