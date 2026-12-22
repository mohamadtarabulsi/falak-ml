# SPDX-License-Identifier: SUL-1.0
"""Exercise seasonal resampling against analytic reference distributions."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.kernel_npts import kernel_npts
from falak_ml.forecast.kernel_npts import kernel_npts_samples


def _panel(freq="D", length=21, horizon=12):
    """Create shuffled panel rows with disjoint supports across series."""
    dates = pd.date_range("2025-01-01", periods=length + horizon, freq=freq)
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": np.arange(len(dates)) + offset,
                }
            )
            for name, offset in [("a", 0), ("b", 100)]
        ]
    ).sample(frac=1, random_state=4)
    return frame[frame.ds < dates[length]], frame[
        frame.ds >= dates[length]
    ].drop(columns="y")


def test_exact_weekday():
    """Match the fixed weekly estimator for every path, including reuse."""
    history, future = _panel()
    options = dict(window=15, decay=0.1)
    for kernel, reference in [
        (kernel_npts, forecast.npts),
        (kernel_npts_samples, forecast.npts_samples),
    ]:
        actual = kernel(kernel="uniform", **options)(history, future, freq="D")
        expected = reference(period=7, **options)(history, future, freq="D")
        pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    "freq,field",
    [
        ("15min", "minute"),
        ("h", "hour"),
        ("D", "weekday"),
        ("W-MON", "day"),
        ("MS", "month"),
    ],
)
def test_calendar(freq, field):
    """Auto calendar picks a recurring feature for each frequency."""
    history, future = _panel(freq=freq)
    expected = kernel_npts(calendar=field)(history, future, freq=freq)
    actual = kernel_npts()(history, future, freq=freq)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("kind", ["gaussian", "exponential"])
def test_weighted(kind):
    """Check exact normalized probabilities for calendar and known columns."""
    history, future = _panel(length=4, horizon=1)
    history["promo"] = history.ds.dt.day == 2
    future["promo"] = True
    model = kernel_npts(kernel=kind, weights=[2, 3], calendar="day")
    distance = np.array([[4, 1], [3, 0], [2, 1], [1, 1]], dtype=float)
    if kind == "gaussian":
        distance = distance**2 / 2
    weights = np.exp(-distance @ [2, 3])
    expected = np.average(np.arange(4), weights=weights)
    result = model(history, future, freq="D").sort_values("unique_id")
    np.testing.assert_allclose(result.prediction, [expected, expected + 100])


def test_custom():
    """Check candidate order and eligible ages using date features."""
    history, future = _panel(length=8, horizon=1)

    def kernel(past, current):
        np.testing.assert_array_equal(past, [[7, 1], [5, 1]])
        np.testing.assert_array_equal(current, [9, 1])
        return [1, 3]

    model = kernel_npts(
        period=2,
        window=4,
        calendar=lambda d: np.column_stack((d.day, d.quarter)),
        kernel=kernel,
    )
    result = model(history, future, freq="D").sort_values("unique_id")
    np.testing.assert_allclose(result.prediction, [4.5, 104.5])


def test_recursion():
    """Preserve each trajectory across repeated values and exact quantiles."""
    history, future = _panel(length=4, horizon=5)
    history["event"] = history.ds.dt.day > 2
    future["event"] = True
    options = dict(calendar=None, kernel="uniform", window=2)
    draws = kernel_npts_samples(num_samples=5000, **options)(
        history, future, freq="D"
    )
    grid = draws.pivot(
        index=["unique_id", "ds"], columns="sample", values="prediction"
    )
    for series in ("a", "b"):
        paths = grid.loc[series].to_numpy()
        assert np.all(paths[1, paths[0] == paths.max()] == paths.max())
    means = kernel_npts(**options)(history, future, freq="D")
    np.testing.assert_allclose(
        draws.prediction.to_numpy().reshape(-1, 5000).mean(axis=1),
        means.prediction,
        atol=0.03,
    )
    tails = kernel_npts_samples(
        num_samples=5000, quantiles=[0.8, 0.2], **options
    )(history, future, freq="D")
    np.testing.assert_array_equal(tails["quantile"], [0.8, 0.2] * len(future))
    np.testing.assert_allclose(
        tails.prediction,
        np.quantile(
            draws.prediction.to_numpy().reshape(-1, 5000), [0.8, 0.2], axis=1
        ).T.ravel(),
    )


def test_delay():
    """Check the final lead after a release delay against a manual origin."""
    history, future = _panel(horizon=3)
    history["promo"] = history.ds.dt.day % 3
    future["promo"] = future.ds.dt.day % 3
    full = pd.concat([history, future.assign(y=5000)]).reset_index(drop=True)
    full["available_at"] = full.ds + pd.Timedelta(2, "D")
    full["known_at"] = full.ds.min()
    model = kernel_npts_samples(calendar=None, num_samples=30, seed=6)
    actual = forecast.probabilistic(
        full, {"draws": model}, horizon=1, windows=1, known=("promo",)
    )
    expected = model(history, future, freq="D")
    expected = expected[expected.ds == future.ds.max()]
    for name, rows in actual.groupby("unique_id"):
        a = rows.sort_values("sample").prediction
        b = expected[expected.unique_id == name].prediction
        np.testing.assert_array_equal(a, b)


def test_no_matches():
    """Ignore zero similarity weights only when other candidates remain."""
    history, future = _panel(length=8, horizon=1)
    model = kernel_npts(kernel="uniform", decay=1e308)
    with pytest.raises(ValueError, match="No eligible match"):
        model(history.assign(event=False), future.assign(event=True), freq="D")
    rows = model(history, future, freq="D")
    np.testing.assert_array_equal(sorted(rows.prediction), [1, 101])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kernel": "unknown"},
        {"calendar": "unknown"},
        {"weights": [0]},
        {"weights": [1, np.inf]},
        {"weights": True},
        {"weights": 1, "kernel": "uniform"},
        {"weights": [], "kernel": lambda p, c: p[:, 0] - c},
        {"seed": -1},
        {"window": 0},
    ],
)
def test_bad_options(kwargs):
    """Reject invalid settings before the model sees data."""
    with pytest.raises(ValueError):
        kernel_npts_samples(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": [1, 2]},
        {"calendar": None, "weights": 1},
        {"calendar": lambda d: d[:-1].day},
        {"calendar": lambda d: np.full(len(d), np.nan)},
        {"calendar": lambda d: d},
        {"kernel": lambda p, c: -np.ones(len(p))},
        {"kernel": lambda p, c: np.full(len(p), np.nan)},
        {"kernel": lambda p, c: c[0]},
    ],
)
def test_bad_callbacks(kwargs):
    """Check shapes and reject non-finite or negative weights."""
    with pytest.raises(ValueError):
        kernel_npts(**kwargs)(*_panel(), freq="D")
