# SPDX-License-Identifier: SUL-1.0
"""Checks lazy prediction, validation boundaries and explicit cache lifetime."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.predictor_store import PredictorStore
from tests import test_forecast_t0

dummy = pytest.importorskip("sklearn.dummy")


def _data():
    t = np.arange(72)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-01", periods=len(t)),
            "y": np.sin(t / 3) + t / 5,
        }
    )


@pytest.fixture(scope="module", name="archive")
def fixture_archive(tmp_path_factory):
    """Builds a calibrated archive shared by read-only tests."""
    path = tmp_path_factory.mktemp("store") / "model.fv"
    model = forecast.Predictor(2, metric="mae").fit(
        _data(), windows=2, calibration_windows=4
    )
    model.save(path)
    return path


def _watch(monkeypatch):
    reads = []
    original = zipfile.ZipFile.read

    def read(self, name, *args, **kwargs):
        if isinstance(name, str) and name.endswith(".model"):
            reads.append(name)
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", read)
    return reads


def test_metadata_and_selective_reads(archive, monkeypatch):
    """Reports and grid construction leave every fitted model on disk."""
    expected = forecast.Predictor.load(archive)
    reads = _watch(monkeypatch)
    equal = pd.testing.assert_frame_equal
    with PredictorStore(archive) as store:
        assert not store.persisted_models
        assert store.model_names == expected.model_names
        assert store.origin == expected.origin
        assert store.weights == expected.weights
        equal(store.make_future_dataframe(), expected.make_future_dataframe())
        equal(store.leaderboard(), expected.leaderboard())
        equal(store.fit_summary(), expected.fit_summary())
        equal(store.validation_predictions(), expected.validation_predictions())
        equal(
            store.calibration_predictions(), expected.calibration_predictions()
        )
        assert not reads
        for n in range(1, 3):
            equal(
                store.predict(model="extra_trees"),
                expected.predict(model="extra_trees"),
            )
            assert reads == ["1.model"] * n
            assert not store.persisted_models
        reads.clear()
        votes = tuple(k for k, v in store.weights.items() if v)
        assert store.persist() == votes
        assert len(reads) == len(votes)
        assert not store.persist()
        assert store.persisted_models == votes
        equal(store.predict(), expected.predict())
        levels = (0.25, 0.5, 0.75)
        equal(
            store.predict_quantiles(quantiles=levels),
            expected.predict_quantiles(quantiles=levels),
        )
        assert len(reads) == len(votes)
        assert store.unpersist() == votes


def test_explicit_cache_and_close(archive, monkeypatch):
    """Pins named members regardless of voting status."""
    reads = _watch(monkeypatch)
    with PredictorStore(archive) as store:
        assert store.persist(["ridge", "ridge"]) == ("ridge",)
        others = ("extra_trees", "naive", "seasonal")
        assert store.persist(None) == others
        assert store.persisted_models == ("ridge", *others)
        store.predict()
        store.predict(model="ridge")
        assert reads == ["0.model", "1.model", "2.model", "3.model"]
        assert store.unpersist("ridge") == ("ridge",)
        assert not store.unpersist("ridge")
        store.predict(model="ridge")
        assert reads[-1] == "0.model"
        assert store.unpersist() == others
        for invalid in (["ridge", "typo"], 42, [], [False], "auto"):
            with pytest.raises(ValueError):
                store.persist(invalid)
        assert not store.persisted_models
    store.close()
    for method in (store.predict, store.persist, store.leaderboard):
        with pytest.raises(ValueError, match="closed"):
            method()


def _rewrite(source, destination, edit):
    with zipfile.ZipFile(source) as bundle:
        parts = {key: bundle.read(key) for key in bundle.namelist()}
    edit(parts)
    with zipfile.ZipFile(destination, "w") as bundle:
        for key, content in parts.items():
            bundle.writestr(key, content)


def test_bad_payload_isolated_and_cache_atomic(archive, tmp_path):
    """An unused bad model cannot block metadata or another valid member."""
    bad = tmp_path / "bad.fv"
    _rewrite(archive, bad, lambda p: p.update({"1.model": b"invalid"}))
    with PredictorStore(bad) as store:
        assert len(store.predict(model="ridge")) == 2
        with pytest.raises(ValueError, match="archive"):
            store.persist(None)
        assert not store.persisted_models
        assert store.persist("ridge") == ("ridge",)
        with pytest.raises(ValueError):
            store.persist(None)
        assert store.persisted_models == ("ridge",)
    with pytest.raises(ValueError):
        forecast.Predictor.load(bad)


@pytest.mark.parametrize("opener", (PredictorStore, forecast.Predictor.load))
@pytest.mark.parametrize(
    "record, field, value",
    [
        # The first entry asks for ZIP version 8.4 to unpack it.
        (b"PK\x01\x02", 6, 84),
        # The directory seems to start far behind the end of the file.
        (b"PK\x05\x06", 19, 64),
    ],
)
def test_damage_that_zipfile_reports_in_its_own_way(
    archive, tmp_path, opener, record, field, value
):
    """One wrong byte must never look like a missing feature or a bad disk."""
    block = bytearray(archive.read_bytes())
    block[block.rindex(record) + field] = value
    bad = tmp_path / "bad.fv"
    bad.write_bytes(block)
    with pytest.raises(ValueError, match="Invalid predictor archive"):
        opener(bad)


def test_file_with_python_objects_names_the_way_to_open_it(tmp_path):
    """A custom model saves, but only Predictor.load can open the file."""
    model = forecast.regression(dummy.DummyRegressor(), scale=False)
    fitted = forecast.Predictor(2).fit_single(_data(), model)
    path = tmp_path / "mine.falak"
    fitted.save(path)
    advice = r"mine\.falak .*Predictor\.load\(path, trusted=True\)"
    with pytest.raises(ValueError, match=advice):
        PredictorStore(path)
    loaded = forecast.Predictor.load(path, trusted=True)
    pd.testing.assert_frame_equal(loaded.predict(), fitted.predict())


@pytest.mark.parametrize("name", ("ridge", "ensemble", "", 0))
def test_bad_manifest_rejected_before_candidate_reads(
    archive, tmp_path, monkeypatch, name
):
    """Ambiguous and reserved member names invalidate the entire archive."""
    bad = tmp_path / "names.fv"

    def edit(parts):
        data = json.loads(parts["predictor.json"])
        data["recipes"][1][0] = name
        parts["predictor.json"] = json.dumps(data)

    _rewrite(archive, bad, edit)
    reads = _watch(monkeypatch)
    with pytest.raises(ValueError):
        PredictorStore(bad)
    assert not reads


def test_single_model_known_releases(tmp_path):
    """The lazy path enforces publication strictly before the origin."""
    frame = _data()
    data = frame.assign(x=frame.ds.dt.day_of_week, known_at=frame.ds.min())
    model = forecast.Predictor(2, known=("x",)).fit_single(
        data, forecast.regression()
    )
    path = tmp_path / "one.fv"
    model.save(path)
    with PredictorStore(path) as store:
        assert store.persist() == ("model",)
        future = store.make_future_dataframe().assign(
            x=2, known_at=store.origin
        )
        with pytest.raises(ValueError):
            store.predict(future)
        future["known_at"] = data.ds.max()
        pd.testing.assert_frame_equal(
            store.predict(future), model.predict(future)
        )


def test_transferred_panel(archive, tmp_path):
    """Transferred models use the active IDs and retain calibration policy."""
    fitted = forecast.Predictor.load(archive)
    shifted = _data().assign(unique_id="b")
    new = fitted.transfer(shifted, use_source_calibration=True)
    path = tmp_path / "transferred.fv"
    new.save(path)
    levels = (0.25, 0.5, 0.75)
    with PredictorStore(path) as store:
        assert set(store.make_future_dataframe().unique_id) == {"b"}
        pd.testing.assert_frame_equal(
            store.predict_quantiles(quantiles=levels),
            new.predict_quantiles(quantiles=levels),
        )


def test_unselected_missing_checkpoint(tmp_path):
    """A frozen member needs a trusted local reference only at first use."""
    original, _ = test_forecast_t0.offline_model(tmp_path)
    model = forecast.checkpoint_model("t0", original, joint=False)
    fitted = forecast.Predictor(2).fit(
        _data(), {"frozen": model, "base": forecast.model("naive")}, windows=2
    )
    path = tmp_path / "saved"
    fitted.save(path)
    with PredictorStore(path) as store:
        pd.testing.assert_frame_equal(store.leaderboard(), fitted.leaderboard())
        pd.testing.assert_frame_equal(store.fit_summary(), fitted.fit_summary())
        pd.testing.assert_frame_equal(
            store.predict(model="base"), fitted.predict(model="base")
        )
        with pytest.raises(ValueError, match="matching local t0"):
            store.persist(None)
        assert not store.persisted_models
    with PredictorStore(path, checkpoints=iter([model])) as store:
        pd.testing.assert_frame_equal(
            store.predict(model="frozen"), fitted.predict(model="frozen")
        )


def test_legacy_and_bad_labels(archive, tmp_path, monkeypatch):
    """Older archives omit labels and invalid metadata fails before loading."""

    def edit(parts):
        data = json.loads(parts["predictor.json"])
        if labels is None:
            data.pop("labels")
        else:
            data["labels"] = labels
        parts["predictor.json"] = json.dumps(data)

    path = tmp_path / "labels.fv"
    labels = None
    _rewrite(archive, path, edit)
    expected = forecast.Predictor.load(path)
    reads = _watch(monkeypatch)
    with PredictorStore(path) as store:
        report = store.fit_summary()
        assert set(report.estimator) == {"Unrecorded", "Weighted average"}
        assert not reads
        pd.testing.assert_frame_equal(store.predict(), expected.predict())

    for labels in ([], {}, {"ridge": [1, 2], "extra_trees": "ab"}):
        _rewrite(archive, path, edit)
        reads.clear()
        for loader in (PredictorStore, forecast.Predictor.load):
            with pytest.raises(ValueError, match="labels"):
                loader(path)
        assert not reads
