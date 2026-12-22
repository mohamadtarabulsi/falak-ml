# SPDX-License-Identifier: SUL-1.0
"""Check waiting times, aggregation, zero runs and publication gaps."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _predict(name, values, **options):
    """Forecast two periods at the end of a single demand history."""
    frame = pd.DataFrame(
        {"ds": pd.date_range("2023-03-01", periods=len(values)), "y": values}
    )
    model = forecast.intermittent(name, **options)
    return forecast.predict(frame, {"f": model}, horizon=2).prediction


@pytest.mark.parametrize(
    ("method", "options", "expected"),
    [
        ("croston", {"alpha": 0.5}, 6 / 2.5),
        ("croston_sba", {"alpha": 0.5}, 0.75 * 6 / 2.5),
        ("croston_optimized", {}, 4.2 / 2.05),
        ("tsb", {"alpha": 0.5, "beta": 0.5}, 6 * 0.5625 / 2),
    ],
)
def test_irregular_arrivals(method, options, expected):
    """Measure a two-period wait, a three-period wait and one final zero."""
    actual = _predict(method, [0, 4, 0, 0, 8, 0], **options)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "method",
    ["croston", "croston_sba", "croston_optimized", "tsb", "adida", "imapa"],
)
def test_empty_and_nonnegative(method):
    """Handle absence of sales and reject negative counts explicitly."""
    assert (_predict(method, [0, 0, 0]) == 0).all()
    with pytest.raises(ValueError, match="nonnegative"):
        _predict(method, [0, 2, -1])


def test_aggregate_alignment():
    """Keep the latest block complete and return per-step units."""
    history = [88, 6, 0, 0, 6, 0, 0]
    np.testing.assert_allclose(_predict("adida", history, period=3), 2)
    for offset in range(3):
        np.testing.assert_allclose(
            _predict("adida", np.roll(history[1:], offset)), 2
        )
    levels = [_predict("adida", history, period=k) for k in (1, 2, 3)]
    np.testing.assert_allclose(
        _predict("imapa", history, period=3), np.mean(levels, axis=0)
    )


@pytest.mark.parametrize("method", ["croston_optimized", "adida", "imapa"])
def test_last_level_repeats_exactly(method):
    """Fall steadily, so that following the last value fits best."""
    bands = forecast.intermittent_quantiles(method, quantiles=(0.5,))
    for start in np.linspace(101.13, 190.77, 40):
        history = np.round(start * 0.99 ** np.arange(40), 2)
        assert _predict(method, history).tolist() == [history[-1]] * 2
    flat = pd.DataFrame(
        {"ds": pd.date_range("2023-03-01", periods=30), "y": 19.99}
    )
    rows = forecast.probabilistic(flat, {"f": bands}, horizon=2)
    assert rows.prediction.tolist() == [19.99] * 2


def test_sales_decay():
    """A discontinued item decays in TSB even without a new arrival."""
    history = [0, 2, 0, 2]
    before = _predict("tsb", history, beta=0.2)
    after = _predict("tsb", history + [0] * 17, beta=0.2)
    np.testing.assert_allclose(after, before * 0.8**17)
    np.testing.assert_allclose(_predict("croston", history + [0] * 17), 1)


def test_invalid_configuration():
    """Reject silently ignored parameters and invalid aggregation widths."""
    with pytest.raises(ValueError, match="Unknown"):
        forecast.intermittent("none")
    with pytest.raises(TypeError, match="Unsupported"):
        forecast.intermittent("imapa", beta=0.5)
    for invalid in (True, np.nan, np.inf, 0, 1.1, "rate"):
        with pytest.raises(ValueError, match="beta"):
            forecast.intermittent("tsb", beta=invalid)
    with pytest.raises(ValueError, match="period"):
        forecast.intermittent("imapa", period=1.5)
    with pytest.raises(ValueError, match="released"):
        _predict("adida", [1, 2], period=3)
