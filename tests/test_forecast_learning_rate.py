# SPDX-License-Identifier: SUL-1.0
"""Exercises a real optimizer sweep, including flat and divergent trials."""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.learning_rate import learning_rate_test

DAILY = Path(__file__).parents[1] / "examples" / "daily.csv"


@pytest.fixture(name="recipe")
def _recipe():
    """Builds an unfitted recipe with one training batch per epoch."""
    pytest.importorskip("torch")
    return forecast.neural(
        "mlp",
        context=14,
        block_size=3,
        hidden_size=8,
        batch_size=256,
        validation_windows=2,
        epochs=3,
    )


def test_fresh_fit_and_forecast(recipe):
    """The proposed rate is on the actual sweep and supports a fresh fit."""
    result = learning_rate_test(recipe, DAILY)
    assert result.suggested_rate in set(result.curve["learning_rate"])
    assert np.isfinite(result.curve).all().all()
    assert result.curve["loss"].min() < result.curve["loss"].iloc[0]
    model = dataclasses.replace(recipe, learning_rate=result.suggested_rate)
    fitted = model.fit(DAILY)
    predictions = fitted.predict(DAILY, horizon=3)
    assert len(predictions) == 6
    assert np.isfinite(predictions["prediction"]).all()


def test_no_descent(recipe):
    """Vanishing steps leave the model unchanged and produce no advice."""
    result = learning_rate_test(recipe, DAILY, start=1e-30, end=1e-25, steps=12)
    assert not result.diverged
    assert result.suggested_rate is None
    assert len(result.curve) == 12
    assert np.allclose(result.curve["loss"], result.curve["loss"].iloc[0])
    np.testing.assert_allclose(
        result.curve["learning_rate"], np.geomspace(1e-30, 1e-25, 12)
    )


def test_holdout_isolation_and_rng(recipe):
    """Holdout values and weights never affect a seeded training sweep."""
    torch = pytest.importorskip("torch")
    frame = pd.read_csv(DAILY)
    frame["weight"] = 1.0
    frame["past"] = frame["y"].astype(float)
    frame["value"] = np.sin(np.arange(len(frame)))
    frame["known_at"] = "2024-01-01"
    frame["region"] = frame["unique_id"]
    spec = dataclasses.replace(recipe, batch_size=13, dropout=0.2)
    options = dict(
        steps=12,
        known=["value"],
        past=["past"],
        categorical=["region"],
        sample_weight="weight",
    )
    state = torch.random.get_rng_state()
    initial = learning_rate_test(spec, frame, **options)
    held = frame.groupby("unique_id").tail(6).index
    frame.loc[held, ["y", "weight", "past", "value"]] = 12345
    after = learning_rate_test(spec, frame, **options)
    pd.testing.assert_frame_equal(initial.curve, after.curve, check_exact=True)
    assert torch.equal(state, torch.random.get_rng_state())
    assert spec.learning_rate == 0.003


def test_stops_early(recipe):
    """A very large update triggers the guard before a rate is proposed."""
    result = learning_rate_test(recipe, DAILY, start=10.0, end=1e5)
    assert result.diverged and len(result.curve) < 8
    assert result.suggested_rate is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start": 0.0},
        {"start": np.inf},
        {"end": False},
        {"end": np.nan},
        {"end": 1e100},
        {"end": 10**500},
        {"end": 1e-5},
        {"steps": 7},
        {"steps": True},
        {"steps": 8.5},
        {"start": 1.0, "end": np.nextafter(1.0, 2.0)},
    ],
)
def test_invalid_arguments(kwargs):
    """Rejects invalid search spaces before touching data or PyTorch."""
    with pytest.raises(ValueError):
        learning_rate_test(forecast.neural(), "absent.csv", **kwargs)


def test_unfitted_recipe_only():
    """The sweep runs from initialization, without mutating trained weights."""
    with pytest.raises(TypeError, match="recipe"):
        learning_rate_test("mlp", DAILY)


def test_scheduler_floor(recipe):
    """No candidate below the stored schedule floor can be suggested."""
    spec = dataclasses.replace(
        recipe, min_lr=0.01, learning_rate=0.012, lr_schedule="step"
    )
    result = learning_rate_test(spec, DAILY, start=0.0001, end=0.009, steps=12)
    assert len(result.curve) == 12
    assert result.curve["loss"].iloc[-1] < result.curve["loss"].iloc[0]
    assert result.suggested_rate is None


def test_numpy_rate():
    """A half-precision scalar can represent a valid optimizer step."""
    rate = np.float16(0.01)
    assert forecast.neural(learning_rate=rate).learning_rate == float(rate)
