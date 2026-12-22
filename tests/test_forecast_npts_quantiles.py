# SPDX-License-Identifier: SUL-1.0
"""Check exact seasonal and calendar quantiles against all possible paths."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.npts_quantiles import kernel_npts_quantiles
from falak_ml.forecast.npts_quantiles import npts_quantiles


def _data(values, horizon=3, name="shop"):
    """Return one daily history and a future grid."""
    dates = pd.date_range("2025-01-06", periods=len(values) + horizon)
    history = pd.DataFrame(
        {"unique_id": name, "ds": dates[: len(values)], "y": values}
    )
    future = pd.DataFrame({"unique_id": name, "ds": dates[len(values) :]})
    return history, future


def test_boundaries():
    """Retain the lower observed value exactly at a probability jump."""
    history, future = _data([0, 10])
    levels = np.array([np.nextafter(0.5, 1), 0.5, 0.25])
    model = npts_quantiles(quantiles=levels, window=2)
    expected = np.array([[10, 0, 0], [10, 10, 0], [10, 10, 0]])
    levels[2] = 0.1
    result = model(history, future, freq="D")
    np.testing.assert_array_equal(result.prediction, expected.ravel())
    assert (result["quantile"].to_numpy()[2::3] == 0.25).all()


def test_repeated_values():
    """Aggregate equal observations before comparing cumulative masses."""
    history, future = _data([0, 20, 0, 0, 0, 0, 0, 0, 0, 0], 1)
    model = npts_quantiles(quantiles=(0.9, np.nextafter(0.9, 1)))
    result = model(history, future, freq="D")
    np.testing.assert_array_equal(result.prediction, [0, 20])


def _enumerate(history, future, levels):
    """Enumerate every path from the previous three dates at each step."""
    path = tuple(history.y)
    inputs = np.concatenate([history.rate, future.rate])
    paths = [(path, 1)]
    expected = []
    for end in range(len(path), len(inputs)):
        positions = np.arange(end - 3, end)
        distance = inputs[positions] - inputs[end]
        weights = np.exp(-0.4 * distance**2 - 0.3 * (end - positions))
        paths = [
            (prior + (prior[pos],), probability * weight / weights.sum())
            for prior, probability in paths
            for pos, weight in zip(positions, weights)
        ]
        support = sorted(set(path))
        cdf = [
            sum(prob for obs, prob in paths if obs[-1] <= threshold)
            for threshold in support
        ]
        expected.extend(np.array(support)[np.searchsorted(cdf, levels)])
    return expected


def test_enumeration():
    """Verify the distribution, including recursive draws of forecast dates."""
    history, future = _data([999, -1, 4, 6], 5)
    history["rate"] = [0, 2, 1, 0]
    future["rate"] = [0, 3, 1, 0, 2]
    levels = np.arange(0.005, 1, 0.01)
    model = kernel_npts_quantiles(
        calendar=None,
        kernel="gaussian",
        weights=0.8,
        window=3,
        decay=0.3,
        quantiles=levels,
    )
    actual = model(history, future, freq="D")
    expected = _enumerate(history, future, levels)
    np.testing.assert_array_equal(actual.prediction, expected)


def test_calendar_panel():
    """Use the same weekdays and eligible ages as seasonal NPTS."""
    histories, futures = zip(
        _data(np.arange(21), 19, "small"),
        _data(np.arange(21) + 100, 19, "large"),
    )
    history = pd.concat(histories).sample(frac=1, random_state=7)
    future = pd.concat(futures).sample(frac=1, random_state=3)
    options = dict(window=15, decay=0.15)
    exact = kernel_npts_quantiles(kernel="uniform", **options)
    seasonal = npts_quantiles(period=7, **options)
    result = exact(history, future, freq="D")
    pd.testing.assert_frame_equal(result, seasonal(history, future, freq="D"))
    assert list(result.unique_id) == list(future.unique_id.repeat(3))
    assert list(result.ds) == list(future.ds.repeat(3))
    assert ((result.unique_id == "large") == (result.prediction >= 100)).all()


def test_delayed_origin():
    """Bridge unavailable targets, including their exogenous inputs."""
    history, future = _data([0, 3, 0, 8, 0, 1], 3)
    history["sale"] = [0, 1, 0, 1, 0, 1]
    future["sale"] = [1, 1, 1]
    data = pd.concat([history, future.assign(y=900)], ignore_index=True)
    data["available_at"] = data.ds + pd.Timedelta(2, "D")
    data["known_at"] = data.ds.min()
    exact = kernel_npts_quantiles(calendar=None, kernel="uniform", window=3)

    def backtest():
        return forecast.probabilistic(
            data, {"exact": exact}, horizon=1, windows=1, known=("sale",)
        )

    result = backtest()
    reference = exact(history, future, freq="D")
    assert (result.ds == future.ds.max()).all()
    np.testing.assert_array_equal(
        result.prediction, reference.prediction.tail(3)
    )
    data.loc[data.ds == future.ds.min(), "y"] = -500
    pd.testing.assert_frame_equal(result, backtest())
    data.loc[data.ds == future.ds.max(), "known_at"] = future.ds.max()
    with pytest.raises(ValueError, match="known|available"):
        backtest()


@pytest.mark.parametrize("factory", [npts_quantiles, kernel_npts_quantiles])
@pytest.mark.parametrize("levels", [None, (), [0.75, 0.75], [0], [np.nan]])
def test_invalid_levels(factory, levels):
    """Only request distinct interior quantile levels."""
    with pytest.raises(ValueError, match="quantiles"):
        factory(quantiles=levels)


def test_no_match():
    """Fail if no historical date shares the forecast weekday."""
    history, future = _data([0, 1, 2])
    with pytest.raises(ValueError, match="No eligible match"):
        kernel_npts_quantiles(kernel="uniform")(history, future, freq="D")
