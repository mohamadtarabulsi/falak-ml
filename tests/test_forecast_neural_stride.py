# SPDX-License-Identifier: SUL-1.0
"""Training windows for unequal histories and aligned neural forecasts."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.joint_neural import joint_neural, load_joint_neural


def _history(size=15, *, aligned=False):
    dates = pd.date_range("2025-01-01", periods=size)
    other = dates if aligned else dates[9:]
    return pd.DataFrame(
        {
            "ds": [*dates, *other],
            "unique_id": ["a"] * len(dates) + ["b"] * len(other),
            "y": np.sin(np.arange(len(dates) + len(other))) + 10.0,
        }
    )


def _recipe(**kwargs):
    return forecast.neural(
        "mlp", context=3, block_size=1, epochs=1, batch_size=1, **kwargs
    )


@pytest.mark.parametrize("name", ["stride", "max_samples_per_ts"])
@pytest.mark.parametrize("bad", [0, -1, 1.2, True])
def test_invalid_window_settings(name, bad):
    """Reject non-integers and negatives before importing the backend."""
    with pytest.raises(ValueError, match=name):
        _recipe(**{name: bad})


def test_window_indices():
    """Keep the latest window even when stride exceeds the history."""
    assert _recipe(stride=20).training_starts(4).tolist() == [3]
    assert _recipe(stride=3).training_starts(8).tolist() == [1, 4, 7]
    assert _recipe(max_samples_per_ts=1).training_starts(12).tolist() == [11]


def test_unequal_histories_and_weights(tmp_path):
    """An independent mask on all windows should give identical estimates."""
    pytest.importorskip("torch")
    data = _history()
    # Row 12 of B lacks the full context, with only days 10 and 11 before it.
    chosen = data.ds.dt.day.isin([9, 12, 15])
    reference = _recipe().fit(
        data.assign(cost=chosen.astype(float)), sample_weight="cost"
    )
    recipe = _recipe(stride=3, max_samples_per_ts=3)
    checkpoint = tmp_path / "training.npz"
    actual = recipe.fit(
        data.assign(cost=np.where(chosen, 1e-200, 1e308)),
        sample_weight="cost",
        checkpoint=checkpoint,
    )
    with np.load(checkpoint, allow_pickle=False) as archive:
        steps = {
            archive[k].item() for k in archive.files if k.endswith(".step")
        }
        assert steps == {4}
    pd.testing.assert_frame_equal(
        actual.predict(data, horizon=2),
        reference.predict(data, horizon=2),
        check_exact=True,
    )
    with pytest.raises(ValueError, match="positive training"):
        recipe.fit(
            data.assign(cost=(~chosen).astype(float)), sample_weight="cost"
        )


def test_validation_precedes_sampling(tmp_path):
    """Two reserved blocks leave the same training data as a cropped fit."""
    pytest.importorskip("torch")
    data = _history(size=17)
    config = _recipe(stride=3, max_samples_per_ts=3)
    baseline = config.fit(data[data.ds.dt.day <= 15])
    checkpoint = tmp_path / "training.npz"
    recipe = dataclasses.replace(config, validation_windows=2)
    held = recipe.fit(data, checkpoint=checkpoint)
    pd.testing.assert_frame_equal(
        baseline.predict(data, horizon=2),
        held.predict(data, horizon=2),
        check_exact=True,
    )
    for settings in ({"stride": 2}, {"max_samples_per_ts": 5}):
        changed = dataclasses.replace(recipe, epochs=2, **settings)
        with pytest.raises(ValueError, match="checkpoint"):
            changed.fit(data, checkpoint=checkpoint, resume=True)


@pytest.mark.parametrize("joint", [False, True])
def test_archive_and_incremental_training(joint, tmp_path):
    """A cap of one trains only on the final complete block at every fit."""
    pytest.importorskip("torch")
    factory = joint_neural if joint else forecast.neural
    load = load_joint_neural if joint else forecast.load_neural
    config = dict(context=3, block_size=2, epochs=1, calendar=False)
    data = _history(size=20, aligned=True)
    prefix = data[data.ds.dt.day <= 15]
    recipe = factory("mlp", stride=2, max_samples_per_ts=1, **config)
    fitted = recipe.fit(prefix)
    path = tmp_path / "model.npz"
    fitted.save(path)
    saved = load(path)
    assert saved.recipe.stride == 2
    assert saved.recipe.max_samples_per_ts == 1
    control = factory("mlp", **config).fit(prefix[prefix.ds.dt.day > 10])
    pd.testing.assert_frame_equal(
        saved.predict(data, horizon=3),
        control.predict(data[data.ds.dt.day > 10], horizon=3),
        check_exact=True,
    )
    updated = saved.fine_tune(data, epochs=1, new_only=True)
    assert updated.recipe.stride == 2
    assert updated.recipe.max_samples_per_ts == 1
    recent = control.fine_tune(
        data[data.ds.dt.day > 15], epochs=1, new_only=True
    )
    pd.testing.assert_frame_equal(
        updated.predict(data, horizon=3),
        recent.predict(data[data.ds.dt.day > 15], horizon=3),
        check_exact=True,
    )
