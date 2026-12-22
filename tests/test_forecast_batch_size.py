# SPDX-License-Identifier: SUL-1.0
"""Check neural capacity probes with real training and controlled failures."""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.batch_size import batch_size_test
from falak_ml.forecast.learning_rate import learning_rate_test
from falak_ml.forecast.neural_dataset import NeuralTrainingDataset

DAILY = Path(__file__).parents[1] / "examples" / "daily.csv"


@pytest.fixture(name="recipe")
def _recipe():
    pytest.importorskip("torch")
    return forecast.neural(
        "mlp",
        context=14,
        block_size=3,
        hidden_size=8,
        batch_size=32,
        validation_windows=2,
        epochs=2,
    )


def test_probe_then_fit(recipe):
    """Preselected windows can be reused with the suggested size."""
    torch = pytest.importorskip("torch")
    dataset = recipe.training_dataset(DAILY).select(range(24))
    state = torch.random.get_rng_state()
    test = batch_size_test(recipe, dataset, sizes=[16, 4, 32], steps=4)
    assert torch.equal(state, torch.random.get_rng_state())
    assert recipe.batch_size == 32
    assert test.training_windows == 24
    assert test.suggested_size == 16
    trials = test.trials
    assert trials["batch_size"].tolist() == [4, 16, 32]
    assert trials["status"].tolist() == ["ok", "ok", "too_large"]
    assert trials["steps"].tolist() == [4, 4, 0]
    assert trials["seconds"][:2].gt(0).all()
    assert np.isnan(trials["seconds"][2])
    assert np.isfinite(trials["loss"][:2]).all()
    assert trials["batch_bytes"][0] * 4 == trials["batch_bytes"][1]
    assert trials["saved_bytes"][1] > trials["saved_bytes"][0] > 0
    chosen = dataclasses.replace(recipe, batch_size=test.suggested_size)
    fitted = chosen.fit_from_dataset(dataset)
    predictions = fitted.predict(DAILY, horizon=3)
    assert len(predictions) == 6
    assert np.isfinite(predictions["prediction"]).all()


def test_accumulation_accounting(recipe):
    """Two full minibatches contribute to the saved bytes in one step."""
    plain = dataclasses.replace(recipe, calendar=False)
    twice = dataclasses.replace(plain, accumulate_grad_batches=2)
    data = plain.training_dataset(DAILY)
    first = batch_size_test(plain, data, sizes=[4], steps=1).trials.iloc[0]
    both = batch_size_test(twice, data, sizes=[4], steps=1).trials.iloc[0]
    assert first["batch_bytes"] == both["batch_bytes"] == 4 * (14 + 3) * 8
    assert both["saved_bytes"] == 2 * first["saved_bytes"]


def test_shift_and_weighted_holdout_exclusion(recipe):
    """Raw and prepared inputs honor shifted release and holdout boundaries."""
    spec = dataclasses.replace(recipe, output_chunk_shift=2)
    frame = pd.read_csv(DAILY)
    frame["promo"] = np.arange(len(frame)) % 3
    frame["known_at"] = "2024-01-01"
    frame["weight"] = 1.0
    roles = {"sample_weight": "weight", "known": ["promo"]}
    full = spec.training_dataset(frame, **roles)
    frame.loc[60, "known_at"] = frame.loc[60, "ds"]
    initial = batch_size_test(spec, frame, sizes=[5], **roles)
    sweep = learning_rate_test(spec, frame, steps=8, **roles)
    assert 0 < initial.training_windows < len(full)
    held = frame.groupby("unique_id").tail(6).index
    frame.loc[held, ["y", "promo", "weight"]] = 12345
    data = spec.training_dataset(frame, **roles)
    after = batch_size_test(spec, data, sizes=[5])
    assert initial.training_windows == len(data)
    assert initial.trials["loss"][0] == after.trials["loss"][0]
    pd.testing.assert_frame_equal(
        sweep.curve,
        learning_rate_test(spec, data, steps=8).curve,
        check_exact=True,
    )


@pytest.mark.parametrize("cpu", [True, False])
def test_exhaustion(monkeypatch, recipe, cpu):
    """Only recognized allocation failures stop testing larger sizes."""
    torch = pytest.importorskip("torch")
    original = NeuralTrainingDataset.probe

    def limited(self, spec, trial):
        if spec.batch_size == 8:
            if cpu:
                raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
            raise torch.OutOfMemoryError("test capacity limit")
        assert spec.batch_size == 4
        return original(self, spec, trial)

    monkeypatch.setattr(NeuralTrainingDataset, "probe", limited)
    result = batch_size_test(recipe, DAILY, sizes=[16, 8, 4])
    assert result.suggested_size == 4
    assert result.trials["status"].tolist() == [
        "ok",
        "out_of_memory",
        "skipped",
    ]
    assert result.trials["steps"].tolist() == [3, 0, 0]


def test_unrelated_error(monkeypatch, recipe):
    """Even errors mentioning memory must propagate if unrecognized."""

    def broken(*_):
        raise RuntimeError("fault in out of memory diagnostics")

    monkeypatch.setattr(NeuralTrainingDataset, "probe", broken)
    with pytest.raises(RuntimeError, match="fault"):
        batch_size_test(recipe, DAILY)


def test_divergence(monkeypatch, recipe):
    """Nonfinite probe losses disqualify a size from recommendations."""

    def fail(dataset, spec, trial):
        assert len(dataset) >= spec.batch_size
        assert trial.record(np.inf)

    monkeypatch.setattr(NeuralTrainingDataset, "probe", fail)
    result = batch_size_test(recipe, DAILY, sizes=[8])
    assert result.suggested_size is None
    assert result.trials["status"].tolist() == ["diverged"]


def test_prepared_options(recipe):
    """Reject conflicting settings even when a full batch cannot be formed."""
    dataset = recipe.training_dataset(DAILY).select([0])
    bad = dataclasses.replace(recipe, context=10)
    with pytest.raises(ValueError, match="context"):
        batch_size_test(bad, dataset)
    with pytest.raises(ValueError, match="roles"):
        learning_rate_test(recipe, dataset, known=["price"])
    with pytest.raises(ValueError, match="frequency"):
        batch_size_test(recipe, dataset, freq="h")
    test = batch_size_test(recipe, dataset)
    assert test.suggested_size is None
    assert set(test.trials["status"]) == {"too_large"}


@pytest.mark.parametrize(
    "options",
    [
        {"steps": False},
        {"steps": 0},
        {"sizes": []},
        {"sizes": 4},
        {"sizes": [8, 8]},
        {"sizes": [3, 4.0]},
        {"sizes": [True]},
    ],
)
def test_invalid(options):
    """Checks arguments before importing the backend or loading data."""
    with pytest.raises(ValueError):
        batch_size_test(forecast.neural(), "missing.csv", **options)


def test_expected_recipe():
    """A model name alone can't supply training parameters."""
    with pytest.raises(TypeError, match="recipe"):
        batch_size_test("mlp", DAILY)
