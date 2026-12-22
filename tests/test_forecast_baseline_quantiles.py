# SPDX-License-Identifier: SUL-1.0
"""Numerical checks of probabilistic benchmarks on rolling, delayed panels."""

from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import baseline_quantiles
from falak_ml.forecast import distribution_scores
from falak_ml.forecast import probabilistic


def _data(values, name="cake"):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2026-01-01", periods=len(values)),
            "y": values,
        }
    )


def _forecast(data, count, model):
    future = _data(range(len(data) + count)).iloc[len(data) :].drop(columns="y")
    result = model(data, future, freq="D")
    return result.prediction.to_numpy().reshape(count, -1)


def test_gaussian_naive():
    """Use RMS error without centering or degrees-of-freedom correction."""
    q = [0.25, 0.5, 0.9]
    model = baseline_quantiles(quantiles=q)
    z = [NormalDist().inv_cdf(level) for level in q]
    q.clear()
    expected = 7 + np.outer(np.sqrt(np.arange(1, 7) * 12.5), z)
    np.testing.assert_allclose(_forecast(_data([0, 3, 7]), 6, model), expected)


def test_gaussian_seasonality():
    """Compare exact period boundaries against AutoGluon's convention."""
    data = _data([1, 3, 14, 4, 7])
    model = baseline_quantiles("seasonal_naive", period=3)
    center = [14, 4, 7, 14, 4, 7, 14]
    sigma = np.sqrt(np.array([1, 1, 2, 2, 2, 3, 3]) * 12.5)
    radius = NormalDist().inv_cdf(0.95) * sigma
    expected = np.stack([center - radius, center, center + radius], axis=1)
    np.testing.assert_allclose(_forecast(data, 7, model), expected)


@pytest.mark.parametrize("n", [1, 2, 7, 8])
def test_short_history_naive(n):
    data = _data(range(n))
    plain = _forecast(data, 3, baseline_quantiles())
    np.testing.assert_equal(
        _forecast(data, 3, baseline_quantiles("seasonal_naive")), plain
    )
    if n == 1:
        np.testing.assert_equal(plain, 0)


def test_empirical_interpolation():
    data = _data([4, 9, 20, 2, 7, 23, 5])
    q = [0.25, 0.5, 0.75]
    model = baseline_quantiles("seasonal_average", period=3, quantiles=q)
    expected = [[7.5, 8, 8.5], [20.75, 21.5, 22.25], [3, 4, 4.5]]
    np.testing.assert_equal(_forecast(data, 6, model), expected * 2)
    marginal = baseline_quantiles("average", quantiles=q)
    np.testing.assert_equal(_forecast(data, 3, marginal), [[4.5, 7, 14.5]] * 3)


def test_unobserved_phase_uses_marginal():
    data = _data([4, 9])
    model = baseline_quantiles("seasonal_average", period=3, quantiles=[0.5])
    np.testing.assert_equal(_forecast(data, 4, model)[:, 0], [6.5, 4, 9, 6.5])
    large = baseline_quantiles(
        "seasonal_average", period=10**24, quantiles=[0.5]
    )
    np.testing.assert_equal(_forecast(data, 4, large), 6.5)


def test_multiseries_order():
    history = pd.concat([_data([0, 1, 2]), _data([7, 8, 9], "bread")])
    future = pd.concat(
        [_data(range(6), name).iloc[3:] for name in ["cake", "bread"]]
    ).drop(columns="y")
    requested = future.sample(frac=1, random_state=7)
    result = baseline_quantiles("average")(
        history.iloc[::-1], requested, freq="D"
    )
    assert list(result.unique_id) == list(requested.unique_id.repeat(3))
    assert list(result.ds) == list(requested.ds.repeat(3))
    np.testing.assert_equal(
        result.prediction.iloc[1::3].to_numpy(),
        np.where(requested.unique_id == "cake", 1, 8),
    )


def test_delayed_targets_advance_uncertainty():
    data = _data([1, 3, 5, 7, 100, 101, 102])
    data["available_at"] = data.ds + pd.Timedelta(days=1)
    models = {
        "base": baseline_quantiles(),
        "week": baseline_quantiles("seasonal_average", period=2),
    }
    rows = probabilistic(data, models, horizon=2, windows=1)
    plain = rows[rows.model == "base"]
    expected = 7 + 2 * np.sqrt([2.0, 3.0]) * NormalDist().inv_cdf(0.95)
    np.testing.assert_allclose(
        plain[plain["quantile"] == 0.95].prediction, expected
    )
    week = rows[rows.model == "week"]
    np.testing.assert_allclose(week[week["quantile"] == 0.5].prediction, [5, 3])
    assert not distribution_scores(rows).empty
    data.loc[4:, "y"] *= 1000
    changed = probabilistic(data, models, horizon=2, windows=1)
    np.testing.assert_equal(
        rows.prediction.to_numpy(), changed.prediction.to_numpy()
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "mean"},
        {"method": []},
        {"period": False},
        {"method": "seasonal_average", "period": -1},
        {"method": "average", "period": 2},
        {"quantiles": [0.5, 0.5]},
        {"quantiles": [1.0]},
        {"quantiles": None},
    ],
)
def test_invalid_specification(kwargs):
    with pytest.raises(ValueError):
        baseline_quantiles(**kwargs)


@pytest.mark.parametrize("release", ["2025-12-31", "2026-01-02", "NaT", None])
def test_invalid_release(release):
    data = _data([2])
    data.attrs["forecast_releases"] = [] if release is None else [release]
    with pytest.raises(ValueError, match="releases"):
        _forecast(data, 1, baseline_quantiles())


def test_bad_origin():
    future = _data(range(3)).iloc[2:].drop(columns="y")
    future.attrs["forecast_origin"] = "2026-01-02"
    with pytest.raises(ValueError, match="origin"):
        baseline_quantiles()(_data([1, 2]), future, freq="D")


def test_extreme_scales():
    model = baseline_quantiles()
    for scale in (1e-170, 1e170):
        predicted = _forecast(_data([0.0, scale]), 2, model)
        normal = _forecast(_data([0.0, 1.0]), 2, model)
        np.testing.assert_allclose(predicted / scale, normal)
    with pytest.raises(ValueError, match="numeric range"):
        _forecast(_data([-1e308, 1e308]), 2, model)
    with pytest.raises(ValueError, match="finite"):
        _forecast(_data([0.0, np.nan]), 2, model)
