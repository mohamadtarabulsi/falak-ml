# SPDX-License-Identifier: SUL-1.0
"""Compare Polars feature tables with pandas, backtests and live forecasts."""

import operator

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.columnar import polars_features
from falak_ml.forecast.lag_group import grouped_lag_features
from falak_ml.forecast.lags import lag_features
from falak_ml.forecast.polars_cv import polars_cv
from falak_ml.forecast.polars_run import fit_polars

pl = pytest.importorskip("polars")

_LOCAL = {
    1: [
        lt.Combine(
            lt.RollingMean(3), lt.Offset(lt.RollingMean(3), 3), operator.sub
        ),
        lt.SeasonalExpandingMean(3),
    ],
    3: [lt.ExpandingQuantile(0.3)],
}
_SHARED = {
    1: [
        lt.Lag(1),
        lt.RollingQuantile(0.6, 5, min_samples=2),
        lt.Combine(lt.Lag(1), lt.Lag(2), operator.sub),
    ],
    2: [lt.SeasonalRollingMean(4, 2)],
}


def _panel():
    dates = pd.date_range("2025-01-01", periods=24)
    panel = pd.DataFrame(
        {
            "unique_id": ["c", "b", "a"] * len(dates),
            "ds": dates.repeat(3),
            "y": np.arange(len(dates) * 3, dtype=float),
            "zone": ["east", "west", "west"] * len(dates),
            "item": [2, 2, 2] * len(dates),
        }
    )
    panel["available_at"] = panel["ds"]
    panel.loc[7, "available_at"] = dates[4]
    return panel


@pytest.mark.parametrize("keys", [(), ("zone", "item")])
@pytest.mark.parametrize("stat", ["sum", "mean", "min", "max", "count"])
def test_complete_tables(keys, stat):
    """Check all rows, publication masks and feature names on a lazy scan."""
    panel = _panel()
    origin = "2025-01-21"
    options = dict(lags=(1, 7), lag_transforms=_LOCAL, origin=origin)
    share = dict(groupby=keys, time_agg=stat)
    result = polars_features(
        pl.from_pandas(panel).lazy(),
        group_lag_transforms=_SHARED,
        **options,
        **share,
    )
    local = lag_features(panel, **options)
    shared = grouped_lag_features(
        panel, lag_transforms=_SHARED, origin=origin, **share
    )
    expected = pd.concat([local, shared.iloc[:, 2:]], axis=1)
    pd.testing.assert_frame_equal(result.to_pandas(), expected)


def test_same_columns_at_prediction():
    """Compare feature values at each held-out origin and one live origin."""
    panel = pl.from_pandas(_panel())
    options = dict(
        lags=(1, 4),
        lag_transforms=_LOCAL,
        group_lag_transforms=_SHARED,
        groupby=("zone",),
        time_agg="mean",
    )
    table = polars_features(panel, **options)
    model = {"ridge": linear_model.Ridge()}
    calls = []

    def capture(inputs):
        calls.append(inputs.select(table.columns))
        return inputs

    polars_cv(
        panel, model, horizon=1, windows=3, before_predict=capture, **options
    )
    live = fit_polars(panel, model, horizon=1, **options)
    live.predict(before_predict=capture)
    assert len(calls) == 4
    actual = pl.concat(calls).sort("unique_id", "ds")
    expected = table.filter(pl.col("ds") >= pd.Timestamp("2025-01-22"))
    assert actual.select("unique_id", "ds").equals(
        expected.select("unique_id", "ds")
    )
    np.testing.assert_allclose(
        actual[:, 2:].to_numpy(), expected[:, 2:].to_numpy()
    )


@pytest.mark.parametrize("stat", ["mean", "count"])
def test_publication_of_last_member(stat):
    """A report exactly at issuance blocks all members of its group."""
    panel = pl.from_pandas(_panel())
    options = dict(
        lags=(),
        groupby=("zone",),
        time_agg=stat,
        group_lag_transforms={2: [lt.Lag(2), lt.RollingMean(2)]},
    )
    result = polars_features(panel, **options)
    at_issue = result.filter(pl.col("ds") == pd.Timestamp("2025-01-05"))
    assert at_issue[:, 2].to_list() == [None, None, 6 if stat == "mean" else 1]
    released = result.filter(pl.col("ds") == pd.Timestamp("2025-01-06"))
    assert released[:, 3].to_list() == (
        [9, 9, 7.5] if stat == "mean" else [2, 2, 1]
    )


def test_prevent_lookahead_and_pandas_materialization(monkeypatch):
    """Replacing a late target must not affect any visible feature."""
    data = pl.from_pandas(_panel())
    altered = data.with_columns(
        y=pl.when(pl.col("y") == 7).then(1e250).otherwise(pl.col("y"))
    )
    options = dict(
        lags=(),
        lag_transforms=_LOCAL,
        group_lag_transforms=_SHARED,
        groupby=("zone",),
        expanding=True,
        quantiles=(0.5,),
        origin="2025-01-05",
    )

    def forbidden(*args, **kwargs):
        del args, kwargs
        pytest.fail(
            "No pandas frame materialization for native Polars features"
        )

    monkeypatch.setattr(pd.DataFrame, "__init__", forbidden)
    assert polars_features(data, **options).equals(
        polars_features(altered, **options)
    )


def test_zero_denominator():
    """A zero divisor leaves the composed column null without leaking inputs."""
    ratio = lt.Combine(lt.Lag(1), lt.Lag(2), operator.truediv)
    data = pl.from_pandas(_panel()).filter(pl.col("unique_id") == "c")
    result = polars_features(data, lags=(), lag_transforms={1: [ratio]})
    assert result.width == 3
    assert result[:4, 2].to_list() == [None, None, None, 2.0]


@pytest.mark.parametrize(
    "keys", [("unknown",), ("zone", "zone"), ("lag1",), ("y",)]
)
def test_invalid_keys(keys):
    """Reject missing, repeated or reserved keys before feature extraction."""
    with pytest.raises(ValueError, match="groupby"):
        polars_features(
            pl.from_pandas(_panel()), groupby=keys, group_lag_transforms=_SHARED
        )


@pytest.mark.parametrize("label", ["west", " ", None])
def test_group_membership(label):
    """All observed rows have an unambiguous group assignment."""
    data = _panel()
    data.loc[3, "zone"] = label
    with pytest.raises(ValueError, match="constant|Group labels"):
        polars_features(
            pl.from_pandas(data),
            groupby=("zone",),
            group_lag_transforms=_SHARED,
        )
