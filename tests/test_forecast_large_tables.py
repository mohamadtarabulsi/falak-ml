# SPDX-License-Identifier: SUL-1.0
"""Large histories are saved as arrays and small ones as readable text."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _predictor_tables


def _data(series=3, periods=60):
    steps = np.arange(series * periods)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(
                [f"shop {index}" for index in range(series)], periods
            ),
            "ds": np.tile(pd.date_range("2025-01-01", periods=periods), series),
            "y": np.sin(steps / 3) + steps % 7,
            "size": np.repeat(np.arange(series), periods),
        }
    )


@pytest.fixture(scope="module", name="fitted")
def fixture_fitted():
    models = {"weekly": forecast.model("seasonal", period=7)}
    return forecast.Predictor(3, static=["size"]).fit(
        _data(), models, windows=2, calibration_windows=2
    )


@pytest.fixture(name="large")
def fixture_large(fitted, tmp_path, monkeypatch):
    monkeypatch.setattr(_predictor_tables, "_LARGE", 10)
    path = tmp_path / "large"
    fitted.save(path)
    return path


def _copy(source, target, change):
    """Rewrites an archive after changing its entries."""
    with zipfile.ZipFile(source) as bundle:
        entries = {name: bundle.read(name) for name in bundle.namelist()}
    change(entries)
    with zipfile.ZipFile(target, "w") as bundle:
        for name, content in entries.items():
            bundle.writestr(name, content)


def test_both_forms_restore_the_same_predictor(fitted, large, tmp_path):
    small = tmp_path / "small"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_predictor_tables, "_LARGE", 10**9)
        fitted.save(small)
    formats = {}
    for path in (small, large):
        with zipfile.ZipFile(path) as bundle:
            manifest = json.loads(bundle.read("predictor.json"))
            formats[path.name] = manifest["format"]
            stored = [n for n in bundle.namelist() if n.endswith(".table")]
            assert bool(stored) == (path == large)
        loaded = forecast.Predictor.load(path)
        for name in (
            "predict",
            "predict_intervals",
            "validation_predictions",
            "calibration_predictions",
            "leaderboard",
        ):
            pd.testing.assert_frame_equal(
                getattr(loaded, name)(), getattr(fitted, name)()
            )
    # Releases before this change still open predictors with small tables.
    assert formats == {
        "small": "falak.predictor.1",
        "large": "falak.predictor.2",
    }


def test_unusual_columns_stay_text():
    """Missing numbers and mixed objects keep the checks of the manifest."""
    dates = pd.date_range("2025-01-01", periods=3)
    plain = pd.DataFrame({"unique_id": ["a", "b", "a"], "ds": dates, "y": 1.5})
    frames = {
        "kept": plain,
        "missing": plain.assign(y=[1.0, np.nan, 2.0]),
        "mixed": plain.assign(unique_id=["a", 1, "b"]),
        "undated": plain.assign(ds=[dates[0], pd.NaT, dates[1]]),
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_predictor_tables, "_LARGE", 1)
        writer = _predictor_tables.Writer()
        entries = {
            name: writer.table(name, frame)["data"]
            for name, frame in frames.items()
        }
    assert entries.pop("kept") == "kept.table"
    assert all(isinstance(rows, list) for rows in entries.values())


def test_columns_keep_their_types(tmp_path):
    """Whole numbers and repeated dates are stored small and return as is."""
    size = 300
    frame = pd.DataFrame(
        {
            "ds": np.tile(pd.date_range("2025-01-01", periods=30), 10),
            "seen": pd.date_range("2025-01-01", periods=size, freq="h"),
            "wide": np.arange(size) * 10**15,
            "below": np.arange(size) - 200,
            "tiny": np.arange(size, dtype=np.uint16),
            "flag": np.arange(size) % 2 == 0,
            "single": np.linspace(0, 1, size, dtype=np.float32),
        }
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_predictor_tables, "_LARGE", 1)
        writer = _predictor_tables.Writer()
        manifest = {"history": writer.table("history", frame)}
    with zipfile.ZipFile(tmp_path / "tables", "w") as bundle:
        writer.save(bundle)
    with zipfile.ZipFile(tmp_path / "tables") as bundle:
        assert _predictor_tables.resolve(bundle, manifest) == ["history.table"]
        with bundle.open("history.table") as stream, np.load(stream) as stored:
            assert stored["0.codes"].dtype == np.uint8
            assert stored["3.small"].dtype == np.int16
    result = pd.DataFrame(manifest["history"]["data"])
    pd.testing.assert_frame_equal(result, frame)


def _compressed(entries):
    with zipfile.ZipFile(io.BytesIO(entries["history.table"])) as nested:
        parts = {name: nested.read(name) for name in nested.namelist()}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as nested:
        for name, content in parts.items():
            nested.writestr(name, content)
    entries["history.table"] = stream.getvalue()


def _objects(entries):
    stream = io.BytesIO()
    np.savez(stream, **{"0.codes": np.array([{}], dtype=object)})
    entries["history.table"] = stream.getvalue()


def _relabel(entries):
    text = entries["predictor.json"].decode()
    entries["predictor.json"] = text.replace(
        "falak.predictor.2", "falak.predictor.1"
    ).encode()


@pytest.mark.parametrize(
    "change",
    [
        _compressed,
        _objects,
        _relabel,
        lambda entries: entries.update({"extra.table": b""}),
        lambda entries: entries.pop("validation.table"),
    ],
    ids=["compressed", "objects", "relabeled", "extra", "missing"],
)
def test_changed_archives_are_rejected(large, tmp_path, change):
    path = tmp_path / "changed"
    _copy(large, path, change)
    with pytest.raises((ValueError, KeyError)):
        forecast.Predictor.load(path)
