# SPDX-License-Identifier: SUL-1.0
"""Check marginal draws against analytic quantiles and native intervals."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import marginal_samples
from falak_ml.forecast import statsforecast_samples


def _frames():
    dates = pd.date_range("2025-01-01", periods=44)
    data = pd.DataFrame({"unique_id": "A", "ds": dates})
    history = data.iloc[:40].assign(y=np.sin(np.arange(40)))
    return history, data.iloc[40:].reset_index(drop=True)


def _bounds(future, levels, values):
    return pd.concat(
        [
            future.assign(quantile=q, prediction=value)
            for q, value in zip(levels, values, strict=True)
        ]
    )


def test_irregular_grid_multiple_batches_and_shuffled_keys() -> None:
    history, future = _frames()
    future = pd.concat([future, future.assign(unique_id="B")])
    levels = (0.1, 0.35, 0.9)
    values = (-3.0, -2.0, 7.0)
    rows = _bounds(future, levels, values).sample(frac=1, random_state=7)
    count = 17000
    predictor = marginal_samples(
        lambda *a, **k: rows, num_samples=count, seed=777
    )
    simulated = predictor(history, future, freq="D")
    reference = np.random.default_rng(777).random(count * len(future))
    expected = np.interp(reference, levels, values)
    np.testing.assert_allclose(simulated.prediction, expected, atol=1e-14)
    np.testing.assert_array_equal(simulated["sample"], np.tile(range(count), 8))
    reverse = predictor(history, future.iloc[::-1], freq="D")
    np.testing.assert_array_equal(
        reverse.prediction.to_numpy().reshape(-1, count)[::-1].ravel(),
        simulated.prediction,
    )
    assert np.count_nonzero(expected == -3) > 10000
    assert np.count_nonzero(expected == 7) > 10000


def test_extreme_values_and_constant_intervals() -> None:
    history, future = _frames()
    value = np.finfo(float).max
    for lower in (-value, value):
        rows = _bounds(future, (0.25, 0.75), (lower, value))
        with np.errstate(over="raise", invalid="raise"):
            result = marginal_samples(lambda *a, data=rows, **k: data)(
                history, future, freq="D"
            )
        assert np.isfinite(result.prediction).all()
        assert result.prediction.min() == lower
        assert result.prediction.max() == value


def test_native_naive_matches_independent_inverse_distribution() -> None:
    models = pytest.importorskip("statsforecast.models")
    history, future = _frames()
    model = models.Naive()
    output = model.forecast(
        y=history.y.to_numpy(), h=4, level=[0, 50, 80, 90, 98]
    )
    draws = statsforecast_samples(model, num_samples=50, seed=11)
    actual = draws(history, future, freq="D")
    grid = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    labels = [
        "lo-98",
        "lo-90",
        "lo-80",
        "lo-50",
        "lo-0",
        "hi-50",
        "hi-80",
        "hi-90",
        "hi-98",
    ]
    probabilities = np.random.default_rng(11).random((4, 50))
    for lead, row in enumerate(probabilities):
        values = [output[name][lead] for name in labels]
        expected = np.interp(row, grid, values)
        np.testing.assert_allclose(
            actual.prediction.iloc[lead * 50 : (lead + 1) * 50], expected
        )


@pytest.mark.parametrize(
    "issue", ["missing", "duplicate", "cross", "single", "sample"]
)
def test_bad_grids(issue) -> None:
    history, future = _frames()
    rows = _bounds(future, (0.25, 0.75), (0, 1))
    if issue == "missing":
        rows = rows.iloc[1:]
    if issue == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]])
    if issue == "cross":
        rows["prediction"] *= -1
    if issue == "single":
        rows = rows.iloc[:4]
    if issue == "sample":
        rows = rows.drop(columns="quantile").assign(sample=[0] * 4 + [1] * 4)
    with pytest.raises(ValueError):
        marginal_samples(lambda *a, **k: rows)(history, future, freq="D")


def test_invalid_arguments_fail_before_fitting() -> None:
    history, future = _frames()
    with pytest.raises(TypeError, match="callable"):
        marginal_samples(None)
    with pytest.raises(ValueError, match="two"):
        statsforecast_samples(None, quantiles=[0.5])
    for invalid in (future.iloc[:0], pd.concat([future, future])):
        with pytest.raises(ValueError, match="future"):
            marginal_samples(lambda: None)(history, invalid, freq="D")
    with pytest.raises(ValueError, match="seed"):
        marginal_samples(lambda: None, seed=-1)
    with pytest.raises(ValueError, match="num_samples"):
        marginal_samples(lambda: None, num_samples=0)
