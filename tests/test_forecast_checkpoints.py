# SPDX-License-Identifier: SUL-1.0
"""Portable predictor archives use only caller-approved local checkpoints."""

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_recipes
from tests import test_forecast_t0


@pytest.fixture(name="checkpoint")
def _checkpoint(tmp_path):
    return test_forecast_t0.offline_model(tmp_path)


def _rows():
    grid = np.arange(45)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "ds": pd.date_range("2025-01-01", periods=len(grid)),
                    "unique_id": name,
                    "y": np.sin(grid / 2 + phase) + grid / 10,
                }
            )
            for name, phase in (("north", 0), ("south", 2))
        ],
        ignore_index=True,
    )


def _files(path):
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"sample")


@pytest.mark.parametrize(
    "family",
    ["chronos", "patchtstfm", "t0", "tirex2", "timesfm", "toto", "toto1"],
)
def test_portable_options(tmp_path, family):
    _files(tmp_path)
    model = forecast.checkpoint_model(family, tmp_path)
    encoded = _local_recipes.encode(model)
    assert str(tmp_path) not in json.dumps(encoded)
    assert encoded["name"] == family
    assert not _local_recipes.requires_panel(model)
    assert _local_recipes.decode(encoded, checkpoints=[model]) is model
    encoded["parameters"]["path"] = "/other"
    with pytest.raises(ValueError, match="matching local"):
        _local_recipes.decode(encoded, checkpoints=[model])


def test_license_and_digest(tmp_path):
    _files(tmp_path)
    (tmp_path / "model.ckpt").write_bytes(b"sample")
    with pytest.raises(ValueError, match="license"):
        forecast.checkpoint_model("tirex", tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        forecast.checkpoint_model("tirex", tmp_path, acknowledge_license=True)
    digest = hashlib.sha256(b"sample").hexdigest()
    model = forecast.checkpoint_model(
        "tirex", tmp_path, acknowledge_license=True, sha256=digest
    )
    model.verify()
    with pytest.raises(ValueError, match="license"):
        forecast.checkpoint_model("timesfm3", tmp_path)
    joint = forecast.checkpoint_model(
        "timesfm3", tmp_path, acknowledge_license=True, joint=True
    )
    assert _local_recipes.requires_panel(joint)
    # Archives from before the question store False for a local folder.
    saved = _local_recipes.encode(joint)
    saved["parameters"]["options"]["acknowledge_license"] = False
    assert _local_recipes.decode(saved, checkpoints=[joint]) is joint
    saved["parameters"]["options"]["joint"] = False
    with pytest.raises(ValueError, match="matching local"):
        _local_recipes.decode(saved, checkpoints=[joint])


def test_reject_bad_bindings(tmp_path):
    with pytest.raises(ValueError, match="family"):
        forecast.checkpoint_model("unlisted", tmp_path)
    with pytest.raises(ValueError, match="directory"):
        forecast.checkpoint_model("chronos", "remote/model")
    with pytest.raises(ValueError, match="revision"):
        forecast.checkpoint_model("chronos", tmp_path, revision="current")
    with pytest.raises(ValueError, match="config.json"):
        forecast.checkpoint_model("chronos", tmp_path)
    _files(tmp_path)
    (tmp_path / "adapter_config.json").touch()
    with pytest.raises(ValueError, match="complete"):
        forecast.checkpoint_model("chronos", tmp_path)


def test_first_use_rechecks_generation_config(tmp_path):
    _files(tmp_path)
    model = forecast.checkpoint_model("chronos", tmp_path, cross_learning=True)
    assert _local_recipes.requires_panel(model)
    (tmp_path / "generation_config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        model(None, None, freq="D")


@pytest.mark.parametrize("joint", [True, False])
def test_saved_checkpoint_lifecycle(checkpoint, tmp_path, joint):
    original, _ = checkpoint
    model = forecast.checkpoint_model("t0", original, joint=joint)
    rows = _rows()
    train = rows[rows.ds < rows.ds.max()]
    predictor = forecast.Predictor(3).fit(
        train,
        {"frozen": model, "base": forecast.model("naive")},
        windows=2,
    )
    predicted = predictor.predict(model="frozen")
    raw = forecast.t0_model(original, joint=joint)
    expected = raw(train, predicted[["ds", "unique_id"]], freq="D")
    np.testing.assert_allclose(predicted.prediction, expected.prediction)
    other = shutil.copytree(
        original, tmp_path.parent / (tmp_path.name + "_copy")
    )
    archive = tmp_path / "saved"
    predictor.save(archive)
    assert str(original).encode() not in archive.read_bytes()
    with pytest.raises(ValueError, match="matching local t0"):
        forecast.Predictor.load(archive)
    wrong = forecast.checkpoint_model("t0", other, joint=not joint)
    with pytest.raises(ValueError, match="matching local t0"):
        forecast.Predictor.load(archive, checkpoints=[wrong])
    copy = forecast.checkpoint_model("t0", other, joint=joint)
    restored = forecast.Predictor.load(archive, checkpoints=[wrong, copy])
    pd.testing.assert_frame_equal(restored.predict(model="frozen"), predicted)
    restored.update(rows[rows.ds == rows.ds.max()])
    updated = restored.predict(model="frozen")
    expected = raw(rows, updated[["ds", "unique_id"]], freq="D")
    np.testing.assert_allclose(updated.prediction, expected.prediction)
    (other / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="changed"):
        forecast.Predictor.load(archive, checkpoints=[copy])
    changed = forecast.checkpoint_model("t0", other, joint=joint)
    with pytest.raises(ValueError, match="matching local t0"):
        forecast.Predictor.load(archive, checkpoints=[changed])


def test_staggered_checkpoint(checkpoint, tmp_path):
    location, _ = checkpoint
    model = forecast.checkpoint_model("t0", location)
    rows = _rows().iloc[:-4]
    predictor = forecast.StaggeredPredictor(forecast.Predictor(2)).fit_single(
        rows, model
    )
    expected = predictor.predict()
    saved = tmp_path / "saved"
    predictor.save(saved)
    with pytest.raises(ValueError, match="matching local t0"):
        forecast.StaggeredPredictor.load(saved)
    copy = forecast.StaggeredPredictor.load(saved, checkpoints=iter([model]))
    pd.testing.assert_frame_equal(copy.predict(), expected)
