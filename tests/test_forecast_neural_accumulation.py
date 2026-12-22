# SPDX-License-Identifier: SUL-1.0
"""Numerical equivalence, update counts and replay across minibatch groups."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _sales(size=24):
    dates = pd.date_range("2025-01-01", periods=size)
    index = np.arange(size)
    return pd.DataFrame(
        {
            "ds": dates,
            "unique_id": "a",
            "y": np.sin(index) + index / 5,
            "importance": index + 1,
        }
    )


@pytest.mark.parametrize("count", [0, False, 1.5, -3])
def test_invalid_group_size(count):
    """Requires positive integral accumulation even without a backend."""
    with pytest.raises(ValueError, match="accumulate_grad_batches"):
        forecast.neural("mlp", accumulate_grad_batches=count)


@pytest.mark.parametrize("joint", [False, True])
def test_short_groups_match_large_batch(joint):
    """Matches 9 + 7 windows despite splitting the last group into 3 + 3 + 1."""
    pytest.importorskip("torch")
    sales = _sales()
    fit_args = {}
    if joint:
        sales = pd.concat(
            [sales, sales.assign(unique_id="b", y=sales.y**2)],
            ignore_index=True,
        )
        factory = forecast.joint_neural
    else:
        factory = forecast.neural
        fit_args["sample_weight"] = "importance"

    def train(batch, count):
        return factory(
            "mlp",
            context=5,
            block_size=2,
            epochs=2,
            batch_size=batch,
            accumulate_grad_batches=count,
            likelihood="gaussian",
            validation_windows=1,
            gradient_clip=0.05,
        ).fit(sales, **fit_args)

    regular = train(9, 1)
    grouped = train(3, 3)
    np.testing.assert_allclose(
        grouped.training.train_loss, regular.training.train_loss, rtol=1e-5
    )
    np.testing.assert_allclose(
        grouped.training.validation_mae,
        regular.training.validation_mae,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        grouped.predict(sales, horizon=3).prediction,
        regular.predict(sales, horizon=3).prediction,
        rtol=1e-5,
        atol=1e-6,
    )


def test_capped_steps_and_replay(tmp_path):
    """Five batches produce two updates per epoch, even on resume."""
    pytest.importorskip("torch")
    sales = _sales(36)
    options = forecast.neural(
        "gru",
        context=5,
        block_size=2,
        epochs=2,
        batch_size=3,
        accumulate_grad_batches=3,
        max_batches_per_epoch=5,
        optimizer="adamw",
        dropout=0.2,
    )
    path = tmp_path / "checkpoint.npz"
    dataclasses.replace(options, epochs=1).fit(sales, checkpoint=path)
    wrong = dataclasses.replace(options, accumulate_grad_batches=2)
    with pytest.raises(ValueError, match="checkpoint"):
        wrong.fit(sales, checkpoint=path, resume=True)
    resumed = options.fit(sales, checkpoint=path, resume=True)
    with np.load(path, allow_pickle=False) as archive:
        assert {
            archive[key].item()
            for key in archive.files
            if key.endswith(".step")
        } == {4}
    artifact = tmp_path / "model.npz"
    resumed.save(artifact)
    restored = forecast.load_neural(artifact)
    assert restored.recipe == options
    control = options.fit(sales)
    pd.testing.assert_frame_equal(
        restored.predict(sales, horizon=4), control.predict(sales, horizon=4)
    )
    extended = _sales(51)
    update = restored.fine_tune(extended, new_only=True)
    assert update.recipe.accumulate_grad_batches == 3
    assert np.isfinite(update.predict(extended, horizon=4).prediction).all()


def test_legacy_archive_uses_one_batch(tmp_path):
    """A saved recipe without the new setting keeps its original predictions."""
    pytest.importorskip("torch")
    sales = _sales()
    original = forecast.neural("mlp", epochs=1).fit(sales)
    path = tmp_path / "legacy.npz"
    original.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    metadata = json.loads(arrays["metadata"].item())
    del metadata["recipe"]["accumulate_grad_batches"]
    arrays["metadata"] = json.dumps(metadata)
    np.savez(path, **arrays)
    restored = forecast.load_neural(path)
    assert restored.recipe.accumulate_grad_batches == 1
    pd.testing.assert_frame_equal(
        restored.predict(sales, horizon=2),
        original.predict(sales, horizon=2),
    )


def test_sweep_clips_once_per_update(monkeypatch):
    """The learning rate sweep scores updates after gradient accumulation."""
    torch = pytest.importorskip("torch")
    original = torch.nn.utils.clip_grad_norm_
    sizes = []

    def measure(*args, **kwargs):
        sizes.append(kwargs["max_norm"])
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", measure)
    recipe = forecast.neural(
        "mlp",
        context=5,
        batch_size=2,
        gradient_clip=0.15,
        accumulate_grad_batches=3,
    )
    trial = forecast.learning_rate_test(recipe, _sales(), steps=8, end=0.001)
    assert len(trial.curve) == 8
    assert sizes == [0.15] * 8
