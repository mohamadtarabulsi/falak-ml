# SPDX-License-Identifier: SUL-1.0
"""Exercise portable joint dynamics, calendars and intermittent demand."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_quantiles_recipes as recipes


def _sales(*, uneven=False):
    noise = np.random.default_rng(3)
    dates = pd.date_range("2025-01-01", periods=50)
    base = noise.normal(size=len(dates)).cumsum()
    first = pd.DataFrame({"ds": dates, "y": base, "unique_id": "a"})
    second = first.assign(
        unique_id="b", y=base * 2 + noise.normal(size=len(base))
    )
    if uneven:
        second = second.iloc[7:]
    return pd.concat([second, first], ignore_index=True)


def _system():
    return forecast.KalmanSystem(
        series=("b", "a"),
        transition=[[1.0]],
        observation=[[2.0], [1.0]],
        process_cov=[[0.1]],
        observation_cov=np.diag([0.3, 0.2]),
        initial_mean=[0.0],
        initial_cov=[[1.0]],
    )


@pytest.mark.parametrize(
    "recipe",
    [
        forecast.state_space_quantiles(forecast.varmax()),
        forecast.state_space_samples(forecast.varmax(), num_samples=8, seed=7),
        forecast.vecm_quantiles(lags=2),
        forecast.vecm_samples(num_samples=11, seed=3),
        forecast.varima_samples(num_samples=16, block_length=2, seed=8),
        forecast.n4sid_samples(order=1, num_samples=8, seed=5),
        forecast.n4sid_samples(order=1, quantiles=(0.2, 0.5, 0.8)),
        forecast.kalman_samples(system=_system(), num_samples=12, seed=7),
        forecast.kalman_samples(system=_system(), quantiles=(0.5,)),
    ],
)
def test_joint_round_trip(recipe):
    """Every model must preserve alignment and its cross-series dependence."""
    descriptor = json.loads(json.dumps(recipes.encode(recipe)))
    restored, (kind, labels) = recipes.decode(descriptor, (0.5,))
    data = _sales()
    if (
        descriptor["name"].startswith("state_space_")
        and importlib.util.find_spec("statsmodels") is None
    ):
        with pytest.raises(ImportError, match=r"falak-ml\[diagnostics\]"):
            forecast.probabilistic(data, {"joint": restored}, horizon=3)
        return
    actual = forecast.probabilistic(data, {"joint": restored}, horizon=3)
    expected = forecast.probabilistic(data, {"joint": recipe}, horizon=3)
    pd.testing.assert_frame_equal(actual, expected)
    assert set(actual[kind]) == set(labels)
    with pytest.raises(ValueError, match="aligned series"):
        forecast.probabilistic(
            _sales(uneven=True), {"joint": restored}, horizon=3
        )


@pytest.mark.parametrize("include_state_space", [False, True])
def test_intermittent_and_state_space_cohorts(tmp_path, include_state_space):
    """Keep the full sales record of each item, including all zero days."""
    data = _sales(uneven=True)
    data["y"] = np.random.default_rng(13).poisson(0.6, size=len(data))
    models = {
        "renewal": forecast.intermittent_samples(num_samples=24, seed=3),
        "croston": forecast.intermittent_quantiles(alpha=0.3),
    }
    if include_state_space:
        pytest.importorskip("statsmodels")
        models.update(
            sarimax=forecast.state_space_quantiles(forecast.sarimax()),
            arima=forecast.state_space_samples(
                forecast.state_space_arima(), num_samples=24, seed=5
            ),
        )
    result = forecast.Predictor(2).fit_quantiles(
        data, windows=2, quantiles=(0.05, 0.5, 0.95), models=models
    )
    path = tmp_path / "specialized.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(
        restored.predict_quantiles(data, models=result.model_names),
        result.predict_quantiles(models=result.model_names),
    )


def _prophet():
    return forecast.prophet_samples(
        num_samples=12,
        seed=17,
        n_changepoints=3,
        holidays=pd.DataFrame(
            {"ds": [pd.Timestamp("2025-01-20")], "holiday": ["sale"]}
        ),
        seasonalities=[{"name": "short", "period": 5, "fourier_order": 1}],
    )


def test_prophet_calendar_round_trip():
    """Data-only restoration preserves holiday dates and named seasonalities."""
    spec = json.loads(json.dumps(recipes.encode(_prophet())))
    restored, signature = recipes.decode(spec, (0.5,))
    assert recipes.encode(restored) == spec
    assert signature == ("sample", tuple(range(12)))


# Prophet 1.6 calls pandas with an argument that pandas 3.1 deprecates.
@pytest.mark.filterwarnings("ignore:The inplace keyword")
def test_prophet_prediction_round_trip(tmp_path, monkeypatch):
    """Exercise calendar fits with unequal starts if Prophet is installed."""
    pytest.importorskip("prophet")
    monkeypatch.chdir(tmp_path)
    recipe = _prophet()
    restored, _ = recipes.decode(recipes.encode(recipe), (0.5,))
    data = _sales(uneven=True)
    pd.testing.assert_frame_equal(
        forecast.probabilistic(data, {"calendar": restored}, horizon=2),
        forecast.probabilistic(data, {"calendar": recipe}, horizon=2),
    )


def test_point_and_invalid_state_recipes_rejected():
    with pytest.raises(ValueError, match="quantiles or paths"):
        recipes.encode(forecast.sarimax())
    descriptor = recipes.encode(
        forecast.state_space_quantiles(forecast.varmax())
    )
    descriptor["parameters"]["model"]["name"] = "unknown"
    with pytest.raises(ValueError):
        recipes.decode(descriptor, (0.5,))
