# SPDX-License-Identifier: SUL-1.0
"""Verify local difference selection against known trends and seasons."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import differencing


def _panel(size=105):
    """Returns independent trend, seasonal and constant histories."""
    t = np.arange(size)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(list("abcde"), size),
            "ds": np.tile(pd.date_range("2025", periods=size), 5),
            "y": np.concatenate(
                [t, t**2, t * 0, t + 10 * (t % 7), t + 10 * (t % 2)]
            ),
        }
    )


def test_kpss():
    """Check the short-bandwidth statistic with a separate matrix formula."""
    values = np.random.default_rng(7).normal(size=100)
    x = values - values.mean()
    weights = np.maximum(
        0, 1 - np.abs(np.subtract.outer(np.arange(100), np.arange(100))) / 5
    )
    expected = np.sum(np.cumsum(x) ** 2) / (100 * (x @ weights @ x))
    assert differencing.kpss(values) == pytest.approx(expected)
    assert differencing.kpss(np.ones(10)) == 0


def test_orders():
    """One period per series, declared seasonal period and bounded counts."""
    frame = _panel()
    orders = differencing.difference_orders(frame, season_length="auto")
    assert orders.unique_id.tolist() == list("abcde")
    assert orders.lags.tolist() == [(1,), (1, 1), (), (7,), (2,)]
    assert orders.rows.tolist() == [104, 103, 105, 98, 103]
    rows = differencing.difference_orders(
        frame, season_length=7, max_diffs=1, max_seasonal_diffs=2
    )
    assert rows["d"].tolist() == [1, 1, 0, 0, 1]
    assert rows["D"].tolist() == [0, 0, 0, 1, 0]
    rows = differencing.difference_orders(
        frame, season_length=7, max_diffs=0, max_seasonal_diffs=0
    )
    assert rows.rows.eq(105).all()
    short = differencing.difference_orders(_panel(7), season_length="auto")
    assert short.rows.eq(7).all()


def test_inversion_and_delay():
    """Every recursive forecast must recover the bridge before evaluation."""
    data = _panel()
    data["available_at"] = data.ds + pd.Timedelta(1, unit="D")
    model = forecast.transform(
        forecast.model("naive"), differences="kpss", season_length="auto"
    )
    result = forecast.backtest(data, {"m": model}, horizon=13, windows=2)
    assert result.bridge.eq(1).all()
    np.testing.assert_allclose(result.prediction, result.actual)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_diffs": True},
        {"max_diffs": -1},
        {"max_seasonal_diffs": 1.5},
        {"season_length": 0},
        {"season_length": "auto", "differences": "auto"},
        {"max_diffs": 3, "differences": "auto"},
    ],
)
def test_bad_settings(kwargs):
    """Reject misspelled, non-integral or unused limits."""
    with pytest.raises(ValueError):
        forecast.transform(
            forecast.model("naive"), **{"differences": "kpss", **kwargs}
        )


def _by_hand(values, season):
    """The documented rule, one pair of rows at a time."""

    def gap(lag):
        pairs = zip(values, values[lag:], strict=False)
        return sum((new - old) ** 2 for old, new in pairs) / (len(values) - lag)

    lag = 1
    steps = range(1, season + 1) if season <= 8 else range(1, 16, 2)
    if len(values) >= 3 * season:
        drift = sum(map(gap, steps)) / len(steps)
        lag = season if gap(season) < drift else 1
    change = [b - a for a, b in zip(values, values[lag:], strict=False)]
    return (lag,) if np.var(change) < np.var(values) / 2 else ()


@pytest.mark.parametrize("season", [7, 15])
@pytest.mark.parametrize("size", [8, 20, 21, 44, 45, 120])
def test_automatic_rule(season, size):
    """Agree with a plain loop in pandas and Polars alike."""
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng([season, size])
    cycle = 6 * np.sin(2 * np.pi * np.arange(size) / season)
    noise = rng.normal(size=size)
    chosen = set()
    for values in (
        50 + noise,
        50 + noise.cumsum(),
        50 + cycle + noise,
        50 + cycle + noise.cumsum(),
        50 + 0.4 * np.arange(size) + noise,
        50 + 0.4 * np.arange(size) + cycle + noise,
    ):
        lags = differencing.automatic(values, season)
        assert lags == _by_hand(values.tolist(), season)
        table = pl.DataFrame(
            {"unique_id": ["a"] * size, "ds": np.arange(size), "y": values}
        )
        design = forecast.preprocess_polars(
            table,
            freq=1,
            horizon=1,
            lags=(1,),
            differences="auto",
            season_length=season,
            max_history=size,
        )
        assert design.differences == lags
        chosen.add(lags)
    if size == 120:
        assert chosen == {(), (1,), (season,)}


def test_a_wandering_level_gets_one_first_difference():
    """A seasonal lag also halves its variance and used to add noise."""
    values = np.random.default_rng(3).normal(size=300).cumsum()
    changes = values[7:] - values[:-7]
    assert np.var(changes) < np.var(values) / 2
    assert differencing.automatic(values, 7) == (1,)
