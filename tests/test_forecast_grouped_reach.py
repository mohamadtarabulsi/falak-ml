# SPDX-License-Identifier: SUL-1.0
"""Check that grouped forecasts read recent dates only, with equal results."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from falak_ml import forecast
from falak_ml.forecast import _grouped_design as design
from falak_ml.forecast import lag_transforms as lt

_HORIZON = 3
_DAYS = 90
_OWN = forecast.LagGroup(
    {1: [lt.Lag(4)], 2: [lt.RollingMean(3)], 5: [lt.RollingMean(3)]}
)
_BOUNDED = {
    "point": ([_OWN], 7),
    "seasonal": (
        [
            _OWN,
            forecast.LagGroup(
                {2: [lt.SeasonalRollingMean(7, 3, min_samples=1)]}
            ),
        ],
        16,
    ),
    "offset": (
        [forecast.LagGroup({1: [lt.Offset(lt.RollingMax(5, 1), 6)]})],
        11,
    ),
    "combined": (
        [
            forecast.LagGroup(
                {1: [lt.Combine(lt.Lag(2), lt.RollingStd(9, 2), np.subtract)]}
            )
        ],
        9,
    ),
    "raw pool": (
        [forecast.LagGroup({3: [lt.RollingMean(8, 1)]}, groupby=["region"])],
        10,
    ),
    "summed pool": (
        [forecast.LagGroup({1: [lt.Lag(12)]}, groupby=(), time_agg="sum")],
        12,
    ),
    "matching": (
        [
            _OWN,
            forecast.LagGroup(
                {1: [lt.RollingMean(13, 1)]}, partition_by=["promo"]
            ),
        ],
        13,
    ),
}
_UNBOUNDED = {
    "expanding": [_OWN, forecast.LagGroup({1: [lt.ExpandingMean()]})],
    "smoothed": [
        _OWN,
        forecast.LagGroup({1: [lt.ExponentiallyWeightedMean(0.3)]}),
    ],
}


def _stores():
    """The last store opens late and one reading is published a day late."""
    rng = np.random.default_rng(4)
    dates = pd.date_range("2025-01-01", periods=_DAYS)
    parts = [
        pd.DataFrame(
            {
                "unique_id": f"store{number}",
                "ds": dates[start:],
                "region": "north" if number < 2 else "south",
                "promo": rng.integers(0, 3, _DAYS - start),
                "y": rng.normal(size=_DAYS - start).cumsum() + 9 * number,
            }
        )
        for number, start in enumerate([0, 0, 0, 40])
    ]
    data = pd.concat(parts, ignore_index=True)
    data["available_at"] = data["ds"]
    late = (data["unique_id"] == "store1") & (data["ds"] == dates[_DAYS - 9])
    data.loc[late, "available_at"] += pd.Timedelta(1, unit="D")
    return data.assign(known_at=pd.Timestamp("2024-12-01"))


def _predict(monkeypatch, groups, strategy):
    """Returns the forecast and the dates each table of features read."""
    data = _stores()
    origin = data["ds"].max() - pd.Timedelta(_HORIZON - 1, unit="D")
    fitted = forecast.fit_grouped_regression(
        data[data["ds"] < origin],
        groups=groups,
        horizon=_HORIZON,
        strategy=strategy,
        estimator=LinearRegression(),
        missing="indicator",
    )
    future = data[data["ds"] >= origin]
    read = []
    build = design.Design

    def record(rows, config):
        read.append(rows["ds"].nunique())
        return build(rows, config)

    with monkeypatch.context() as patch:
        patch.setattr(design, "Design", record)
        future = future.drop(columns=["y", "available_at", "region"])
        return fitted.predict(future=future), set(read)


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
@pytest.mark.parametrize("name", _BOUNDED)
def test_a_forecast_reads_the_dates_its_windows_reach(
    monkeypatch, name, strategy
):
    groups, reach = _BOUNDED[name]
    recent, read = _predict(monkeypatch, groups, strategy)
    assert read == {reach + _HORIZON}
    monkeypatch.setattr(design.Config, "recent", lambda self, rows, _: rows)
    whole, read = _predict(monkeypatch, groups, strategy)
    assert read == {_DAYS}
    pd.testing.assert_frame_equal(recent, whole, rtol=1e-12)


@pytest.mark.parametrize("name", _UNBOUNDED)
def test_a_statistic_of_all_dates_reads_all_dates(monkeypatch, name):
    _, read = _predict(monkeypatch, _UNBOUNDED[name], "recursive")
    assert read == {_DAYS}


def test_a_history_shorter_than_the_windows_stays_whole(monkeypatch):
    groups = [forecast.LagGroup({1: [lt.RollingMean(200, min_samples=1)]})]
    _, read = _predict(monkeypatch, groups, "recursive")
    assert read == {_DAYS}
