# SPDX-License-Identifier: SUL-1.0
"""Loaders that open only the file whose fingerprint was noted."""

import hashlib
import inspect
import os

import pandas as pd
import pytest

from falak_ml import effects
from falak_ml import forecast
from falak_ml import groups
from falak_ml import recommend
from falak_ml import survival
from falak_ml import tables
from falak_ml.forecast.live_predictor import LivePredictor


@pytest.fixture(name="predictor", scope="module")
def _predictor():
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=30),
            "y": [float(day % 7) for day in range(30)],
        }
    )
    models = {"week": forecast.seasonal(7), "day": forecast.seasonal(1)}
    return forecast.Predictor(2).fit(data, models, windows=2)


class _Trap:
    """Creates a file when it is opened."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return os.mkdir, (str(self.marker),)


def test_matches_the_standard_library(tmp_path):
    path = tmp_path / "large.bin"
    path.write_bytes(bytes(range(256)) * 5000)
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert forecast.file_sha256(path) == expected
    assert forecast.file_sha256(str(path)) == expected


def test_same_file_opens_and_changed_file_does_not(predictor, tmp_path):
    path = tmp_path / "sales.falak"
    for kind, saved in (
        (forecast.Predictor, predictor),
        (LivePredictor, LivePredictor(predictor)),
    ):
        saved.save(path)
        mark = forecast.file_sha256(path)
        for spelled in (mark, mark.upper(), f" {mark}\n"):
            assert kind.load(path, sha256=spelled).origin == saved.origin
        other = "0" * 64
        with pytest.raises(ValueError, match="not the file you expected"):
            kind.load(path, sha256=other)
        path.write_bytes(b"")
        with pytest.raises(ValueError, match="not the file you expected"):
            kind.load(path, sha256=mark)


def test_refuses_before_running_stored_code(tmp_path):
    marker, path = tmp_path / "ran", tmp_path / "model.falak"
    forecast.save_object({"fine": 1}, path)
    mark = forecast.file_sha256(path)
    forecast.save_object(_Trap(marker), path)
    for load in (
        forecast.load_object,
        forecast.Predictor.load,
        LivePredictor.load,
        tables.TablePredictor.load,
        forecast.load_regression,
    ):
        with pytest.raises(ValueError, match="model.falak is not the file"):
            load(path, trusted=True, sha256=mark)
    assert not marker.exists()
    forecast.load_object(path, trusted=True, sha256=forecast.file_sha256(path))
    assert marker.exists()


def test_opens_the_checked_copy(tmp_path, monkeypatch):
    """A file swapped right after the check is not the one that opens."""
    path = tmp_path / "model.falak"
    forecast.save_object("original", path)
    mark = forecast.file_sha256(path)
    real = hashlib.file_digest

    def swapped(stream, name):
        result = real(stream, name)
        forecast.save_object("swapped", path)
        return result

    monkeypatch.setattr(hashlib, "file_digest", swapped)
    assert forecast.load_object(path, trusted=True, sha256=mark) == "original"
    assert forecast.load_object(path, trusted=True) == "swapped"


@pytest.mark.parametrize("wrong", ["", "abc", "g" * 64, "0" * 63, 7])
def test_explains_a_malformed_fingerprint(tmp_path, wrong):
    path = tmp_path / "model.falak"
    forecast.save_object(1, path)
    with pytest.raises(ValueError, match="file_sha256"):
        forecast.load_object(path, trusted=True, sha256=wrong)


def test_cloud_file(tmp_path):
    fsspec = pytest.importorskip("fsspec")
    path = tmp_path / "model.falak"
    forecast.save_object("here", path)
    with fsspec.open("memory://models/model.falak", "wb") as stream:
        stream.write(path.read_bytes())
    url = "memory://models/model.falak"
    mark = forecast.file_sha256(url)
    assert mark == forecast.file_sha256(path)
    assert forecast.load_object(url, trusted=True, sha256=mark) == "here"
    with pytest.raises(ValueError, match="not the file you expected"):
        forecast.load_object(url, trusted=True, sha256="1" * 64)


def _loaders():
    """Yields every public function that opens one saved file."""
    # These take a name, a link to a server or a whole folder.
    other = {"load_dataset", "load_mlflow", "load_distributed_snapshot"}
    for name in dir(forecast):
        value = getattr(forecast, name)
        if name.startswith("load_") and name not in other:
            yield name, value
        for part in ("load", "load_calibrated"):
            if inspect.isclass(value) and hasattr(value, part):
                yield f"{name}.{part}", getattr(value, part)


def test_every_loader_checks_the_fingerprint(tmp_path):
    loaders = dict(_loaders())
    for part in (effects, groups, recommend, survival, tables):
        for value in map(part.__dict__.get, part.__all__):
            if inspect.isclass(value) and hasattr(value, "load"):
                loaders[f"{value.__name__}.load"] = value.load
    assert {"GroupFinder.load", "SurvivalPredictor.load"} <= set(loaders)
    assert {"Predictor.load", "load_onnx", "Components.load"} <= set(loaders)
    path = tmp_path / "model.falak"
    path.write_bytes(b"changed")
    for name, load in loaders.items():
        option = inspect.signature(load).parameters.get("sha256")
        assert option is not None and option.default is None, name
        with pytest.raises(ValueError, match="model.falak is not the file"):
            load(path, sha256="0" * 64)
