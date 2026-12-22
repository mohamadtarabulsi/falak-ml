# SPDX-License-Identifier: SUL-1.0
"""Parity of rectangular Polars feature batches with the grouped fallback."""

import numpy as np
import pytest

from falak_ml import forecast
from falak_ml.forecast import polars_grid

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")


def _history(regular=True, temporal=True):
    """Build a shuffled rectangular panel with sub-period releases."""
    rng = np.random.default_rng(41)
    delays = np.array([0, 1, 9, 10, 11, 20])
    if regular:
        delay = np.repeat(delays, 29)
    else:
        delay = rng.choice(delays, size=len(delays) * 29)
    ticks = np.tile(np.arange(29) * 10, len(delays))
    data = pl.DataFrame(
        {
            "unique_id": np.repeat([12, 1, 5, 11, 2, 7], 29),
            "ds": ticks,
            "available_at": ticks + delay,
            "y": rng.normal(size=len(ticks)),
        }
    ).sample(fraction=1, shuffle=True, seed=33)
    if temporal:
        data = data.cast(
            {"ds": pl.Datetime("ns"), "available_at": pl.Datetime("ns")}
        )
    return data


def _disable(monkeypatch):
    monkeypatch.setattr(polars_grid, "layout", lambda *_: None)
    monkeypatch.setattr(polars_grid, "point_lags", lambda *_: None)


@pytest.mark.parametrize("temporal", [True, False])
@pytest.mark.parametrize("regular", [True, False])
@pytest.mark.parametrize("limit", [None, 16])
def test_matches_grouped_implementation(monkeypatch, temporal, regular, limit):
    """Compare the full design and forecasts across several rolling cutoffs."""
    args = dict(
        horizon=[1, 3],
        max_history=limit,
        lags=(3, 4, 7),
        freq="10ns" if temporal else 10,
    )
    frame = _history(regular, temporal)

    def results():
        return (
            forecast.preprocess_polars(frame, **args).to_frame(),
            forecast.polars_cv(frame, windows=3, **args),
        )

    design, backtest = results()
    _disable(monkeypatch)
    reference, forecasts = results()
    testing.assert_frame_equal(design, reference, check_exact=True)
    testing.assert_frame_equal(backtest, forecasts, check_exact=True)


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_prediction_slots(monkeypatch, strategy):
    """Include recursive feedback across series and near-bound delays."""
    data = _history(False, False).with_columns(
        available_at=pl.when(pl.col("ds") >= 250)
        .then(pl.col("ds"))
        .otherwise(pl.col("available_at"))
    )

    def predict():
        return forecast.fit_polars(
            data, horizon=4, freq=10, strategy=strategy, lags=(3, 4)
        ).predict()

    result = predict()
    _disable(monkeypatch)
    testing.assert_frame_equal(result, predict(), check_exact=True)


def test_release_on_grid_boundary():
    """A delay of exactly one step requires a two-step lag."""
    data = _history(True, False)
    with pytest.raises(
        ValueError, match="Unreleased|Insufficient|insufficient"
    ):
        forecast.preprocess_polars(data, horizon=1, freq=10, lags=(2,))
    rows = forecast.preprocess_polars(
        data, horizon=1, freq=10, lags=(3,)
    ).to_frame()
    assert rows.filter(pl.col("unique_id") == "7")["ds"].max() == 260


def test_extreme_delay():
    """Computing a constant delay may exceed the signed integer range."""
    observed = np.arange(5, dtype=np.int64) - (2**63 - 1)
    released = np.arange(5, dtype=np.int64) + (2**63 - 5)
    frame = pl.DataFrame(
        {
            "ds": observed,
            "available_at": released,
            "unique_id": ["a"] * 5,
            "y": observed,
        }
    )
    dates, step = polars_grid.layout(frame)
    indexes = polars_grid.releases(frame, dates, step, len(dates))
    assert indexes.to_list() == [5] * 5


def test_reject_shared_calendar_gap():
    """Equal-length identical series still need to match freq."""
    frame = _history(True, False).filter(pl.col("ds") != 80)
    with pytest.raises(ValueError, match="regular calendar"):
        forecast.preprocess_polars(frame, horizon=1, freq=10)


def test_unpublished_lag_omitted():
    """Exclude equality at a training origin but retain the next lag."""
    data = _history(True, False).filter(pl.col("unique_id") == 1)
    frame = data.with_columns(
        available_at=pl.when(pl.col("ds") == 100)
        .then(110)
        .otherwise(pl.col("ds"))
    )
    result = forecast.preprocess_polars(
        frame, horizon=1, freq=10, lags=(1, 2)
    ).to_frame()
    assert 110 not in result["ds"]
    assert (
        result.filter(pl.col("ds") == 120)["lag2"].item()
        == frame.filter(pl.col("ds") == 100)["y"].item()
    )
