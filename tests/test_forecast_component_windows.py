# SPDX-License-Identifier: SUL-1.0
"""Causal window summaries over labeled, paired scenarios."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import Components


def _series(values=(1, 3, 2, 8)):
    return Components(
        values, dates=pd.date_range("2025-02-01", periods=len(values))
    )


def _paired():
    """Returns late releases on two independently scaled components."""
    days = pd.date_range("2025-02-01", periods=7).delete(3)
    grid = days.to_numpy(dtype="datetime64[ns]")[:, None].repeat(2, axis=1)
    grid[1, 1] = grid[4, 1] + np.timedelta64(1, "ns")
    grid[-1, 0] += np.timedelta64(14, "D")
    return Components(
        np.random.default_rng(17).normal(size=(6, 2, 3)),
        dates=days,
        components=["produce", "bakery"],
        static=pd.DataFrame({"store": [1, 2]}, index=["produce", "bakery"]),
        available_at=grid,
    )


@pytest.mark.parametrize(
    "method, reference, options",
    [
        ("mean", np.mean, {}),
        ("sum", np.sum, {}),
        ("min", np.min, {}),
        ("max", np.max, {}),
        ("quantile", np.quantile, {"q": 0.8}),
        ("std", np.std, {"ddof": 1}),
    ],
)
def test_expanding(method, reference, options):
    """Every prefix keeps all labels, draws and fixed attributes."""
    paths = _paired()
    result = paths.expanding(method, min_periods=2, **options)
    expected = [
        reference(paths.to_array()[:end], axis=0, **options)
        for end in range(2, 7)
    ]
    np.testing.assert_allclose(result.to_array(), expected)
    assert result.components == paths.components
    assert result.dates.equals(paths.dates[1:])
    pd.testing.assert_frame_equal(result.static, paths.static)
    pd.testing.assert_frame_equal(
        result.available_at, paths.available_at.cummax().iloc[1:]
    )


@pytest.mark.parametrize(
    "mode,options",
    [
        ("rolling", {"window": 2}),
        ("expanding", {}),
        ("ewm", {"alpha": 0.25}),
    ],
)
def test_shifted_releases(mode, options):
    """Never expose the current value or depend on its publication."""
    paths = _paired()
    transform = getattr(paths, mode)
    included = transform(min_periods=2, **options)
    shifted = transform(include_current=False, min_periods=2, **options)
    np.testing.assert_allclose(shifted.to_array(), included.to_array()[:-1])
    expected = np.maximum(
        included.available_at.to_numpy()[:-1], paths.dates.to_numpy()[2:, None]
    )
    np.testing.assert_array_equal(shifted.available_at.to_numpy(), expected)
    assert shifted.dates.equals(paths.dates[2:])
    assert shifted.available_at.iloc[-1, 0] == paths.dates[-1]
    assert shifted.available_at.iloc[0, 1] == paths.available_at.iloc[1, 1]


@pytest.mark.parametrize("mode", ["rolling", "expanding"])
def test_custom_reducer(mode):
    """The reducer sees only one read-only vector per draw and window."""
    paths = _paired()
    calls = []

    def spread(values):
        assert values.base is None and not values.flags.writeable
        calls.append(values.copy())
        return np.ptp(values)

    options = {"window": 3} if mode == "rolling" else {}
    actual = getattr(paths, mode)(
        method=spread, include_current=False, min_periods=2, **options
    )
    values = paths.to_array()
    windows = [
        values[max(0, end - options.get("window", 6)) : end]
        for end in range(2, 6)
    ]
    np.testing.assert_allclose(
        actual.to_array(), [np.ptp(block, axis=0) for block in windows]
    )
    assert len(calls) == 4 * 2 * 3
    np.testing.assert_array_equal(calls[-1], windows[-1][:, 1, 2])


@pytest.mark.parametrize(
    "decay", [{"alpha": 0.5}, {"span": 3}, {"com": 1}, {"halflife": 1}]
)
def test_exponential_weights(decay):
    """Checks independent weighted mean, sum and corrected variance."""
    paths = _paired()
    means = []
    totals = []
    variances = []
    for end in range(1, 7):
        block = paths.to_array()[:end]
        weights = 0.5 ** np.arange(end - 1, -1, -1)[:, None, None]
        total = (weights * block).sum(axis=0)
        mean = total / weights.sum()
        means.append(mean)
        totals.append(total)
        if end > 1:
            denominator = (
                weights.sum() - np.square(weights).sum() / weights.sum()
            )
            variances.append(
                (weights * np.square(block - mean)).sum(axis=0) / denominator
            )
    np.testing.assert_allclose(paths.ewm(**decay).to_array(), means)
    np.testing.assert_allclose(paths.ewm("sum", **decay).to_array(), totals)
    var = paths.ewm("var", **decay)
    np.testing.assert_allclose(var.to_array(), variances)
    assert var.dates.equals(paths.dates[1:])
    pd.testing.assert_frame_equal(
        var.available_at, paths.available_at.cummax().iloc[1:]
    )


def test_recursive_and_population():
    """Recursive weights initialize from the first value."""
    paths = _series()
    smoothed = paths.ewm(alpha=0.5, adjust=False)
    np.testing.assert_allclose(smoothed.to_array().ravel(), [1, 2, 2, 5])
    assert smoothed.available_at is None
    std = paths.ewm("std", alpha=0.5, adjust=False, bias=True)
    np.testing.assert_allclose(
        std.to_array().ravel(), [0, 1, 0.5**0.5, 9.25**0.5]
    )


def test_numerical_limits():
    """Handles representable means even when a cumulative sum overflows."""
    limit = np.finfo(float).max
    enormous = _series([limit, limit])
    np.testing.assert_array_equal(
        enormous.expanding().to_array(), enormous.to_array()
    )
    with pytest.raises(ValueError, match="finite"):
        enormous.expanding("sum")
    paths = _series()
    np.testing.assert_allclose(
        paths.ewm(halflife=1e100).to_array(), paths.expanding().to_array()
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"span": 2, "alpha": 0.5},
        {"span": True},
        {"alpha": 0},
        {"alpha": 10**400},
        {"halflife": -1},
        {"com": -0.1},
        {"com": np.nan},
        {"span": 0.5},
        {"span": 3, "method": "median"},
        {"span": 3, "adjust": None},
        {"span": 3, "bias": True},
        {"span": 3, "method": "sum", "adjust": False},
        {"span": 3, "method": "std", "min_periods": 1},
        {"span": 3, "min_periods": 5},
        {"span": 3, "include_current": 0},
    ],
)
def test_invalid_weighted_windows(kwargs):
    with pytest.raises(ValueError):
        _series().ewm(**kwargs)


@pytest.mark.parametrize(
    "output", [None, True, np.inf, "1", [1], np.nan, 10**400]
)
def test_invalid_callback_output(output):
    with pytest.raises(ValueError, match="scalar"):
        _series().expanding(lambda _: output)


def test_invalid_windows():
    with pytest.raises(ValueError, match="min_periods"):
        _series().expanding(min_periods=4, include_current=False)
    with pytest.raises(ValueError, match="two or more dates"):
        _series([1]).expanding(include_current=False)
    with pytest.raises(ValueError, match="custom"):
        _series().rolling(2, np.max, ddof=1)
