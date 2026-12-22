# SPDX-License-Identifier: SUL-1.0
"""Tests smoothing forecasts on seasonal, signed and delayed observations."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _innovations
from falak_ml.forecast import _local_recipes


def _future(model, values):
    """Returns eight out-of-sample points for a single item."""
    return forecast.predict(
        pd.DataFrame(
            {
                "ds": pd.date_range("2024-01-01", periods=len(values)),
                "y": values,
            }
        ),
        {"fit": model},
        horizon=8,
    )["prediction"].to_numpy()


@pytest.mark.parametrize("method", ["ets", "auto_ets", "auto_ces"])
@pytest.mark.parametrize("value", [-4.0, 0.0, 15.0])
def test_constant(method, value):
    """Zero innovations maintain a constant series at all horizons."""
    result = _future(forecast.model(method), np.full(30, value))
    np.testing.assert_allclose(result, value)


@pytest.mark.parametrize(
    "model",
    [
        forecast.ets("AAA", period=4),
        forecast.ets("MAM", period=4, damped=True),
        forecast.ets("MMM", period=4),
        forecast.auto_ets(period=4),
        forecast.auto_ces(period=4),
    ],
)
def test_cycle(model):
    """Seasonal indices respect the forecast origin inside a cycle."""
    cycle = np.tile([20, 11, 4, 8], 12)
    np.testing.assert_allclose(
        _future(model, cycle[:37]), cycle[37:45], atol=1e-6
    )


def test_additive_trend():
    """A fitted additive trend continues its last slope."""
    values = np.arange(60, dtype=float)
    np.testing.assert_allclose(
        _future(forecast.ets(), values[:-8]), values[-8:], atol=0.01
    )


def test_known_innovations():
    """Hand-calculated smoothing errors fix the sign and order of updates."""
    rollout = _innovations.ets_candidate("AAN", 1, False)[0]
    # Levels 2, 3, 5.25 and slopes 0, 0.5, 1.375.
    loss, correction, points = rollout([2, 4, 7], [0.5, 0.5], 2)
    assert loss == 4 + 3.5**2
    assert correction == 0
    assert points == [6.625, 8.0]


def test_complex_states():
    """The second latent coordinate affects the next complex prediction."""
    rollout, _, _ = _innovations.complex_candidate("none", 1)
    loss, _, points = rollout([0, 2], [1.5, 0.75], 2)
    assert loss == 4
    assert points == [1.5, 0.375]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(code="ZAN"),
        dict(code="NNN"),
        dict(code="AAA"),
        dict(period=True),
        dict(code="ANN", damped=True),
    ],
)
def test_invalid_structure(kwargs):
    """Undefined combinations are rejected before training."""
    with pytest.raises(ValueError):
        forecast.ets(**kwargs)


def test_multiplicative_domain():
    """Zero targets are invalid for relative errors."""
    with pytest.raises(ValueError, match="positive"):
        _future(forecast.ets("MAN"), np.arange(10))


def test_short_history():
    """Auto selection skips infeasible seasonal structures."""
    with pytest.raises(ValueError, match="cycles"):
        _future(forecast.ets("ANA", period=6), np.ones(10))
    for factory in (forecast.auto_ces, forecast.auto_ets):
        np.testing.assert_array_equal(
            _future(factory(period=6), np.ones(10)), np.ones(8)
        )


@pytest.fixture(name="searched")
def _searched(monkeypatch):
    """Records each structure that an automatic search estimates."""
    codes = []
    build = _innovations.ets_candidate

    def record(code, period, damped):
        codes.append(code + "d" * damped)
        return build(code, period, damped)

    monkeypatch.setattr(_innovations, "ets_candidate", record)
    return codes


@pytest.mark.parametrize(
    ("low", "period", "common", "count"),
    [
        (1, 4, "ANN MNN AAN AANd MAN MANd ANA MNM AAA AAAd MAMd", 30),
        (1, 1, "ANN MNN AAN AANd MAN MANd", 10),
        (-1, 4, "ANN AAN AANd ANA AAA AAAd", 6),
        (0, 1, "ANN AAN AANd", 3),
    ],
)
def test_forms_searched(searched, low, period, common, count):
    """A search leaves out the forms that the series cannot have."""
    values = np.tile([3, 0, 1, 2], 6) + low
    _future(forecast.auto_ets(period=period), values)
    assert searched == common.split()
    searched.clear()
    _future(forecast.auto_ets(period=period, forms="all"), values)
    assert len(set(searched)) == len(searched) == count
    assert set(common.split()) <= set(searched)


def test_all_forms_find_exponential_growth():
    """Only the full search has a trend that grows by a fixed percentage."""
    values = 5 * 1.1 ** np.arange(48)
    full = _future(forecast.auto_ets(forms="all"), values[:40])
    np.testing.assert_allclose(full, values[40:], rtol=1e-3)
    common = _future(forecast.auto_ets(), values[:40])
    assert (common[1:] < values[41:] * 0.99).all()


@pytest.mark.parametrize("forms", ["eight", None, ["all"]])
def test_unknown_forms(forms):
    """A misspelled search stops before any fit."""
    with pytest.raises(ValueError, match="common"):
        forecast.auto_ets(forms=forms)


def test_old_recipes_keep_the_full_search(searched):
    """A model saved by 0.6.0 has no forms, and it compared all of them."""
    old = {"name": "auto_ets", "parameters": {"period": 4}}
    recipe = _local_recipes.decode(old)
    assert _local_recipes.encode(recipe)["parameters"] == {
        "period": 4,
        "forms": "all",
        "max_history": None,
        "legacy": True,
    }
    _future(recipe, np.arange(1, 25))
    assert len(searched) == 30


def test_score_excludes_initial_cycle():
    """Only errors after warmup enter the likelihood for all structures."""
    for candidate in (
        _innovations.ets_candidate("ANN", 1, False),
        _innovations.complex_candidate("none", 1),
    ):
        rollout, params = candidate[:2]
        _, _, one = rollout([10, 20], params, 1)
        loss, _, _ = rollout([10, 20, one[0] + 5], params, 0, skip=2)
        assert loss == pytest.approx(25)
