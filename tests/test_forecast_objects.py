# SPDX-License-Identifier: SUL-1.0
"""Tests that every fitted model can be saved, whatever it contains."""

import functools
import importlib.metadata
import os
import pickle
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import gaussian_process
from sklearn import linear_model
from sklearn import neural_network
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import forecast
from falak_ml.forecast import objects
from falak_ml.forecast import serving


class Median(base.RegressorMixin, base.BaseEstimator):
    """A user's own estimator, which has no data-only format."""

    def fit(self, design, target):
        del design
        self.level_ = float(np.median(target))
        return self

    def predict(self, design):
        return np.full(len(design), self.level_)


class _Payload:
    """Runs a command when its pickle is opened."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


_MODELS = {
    "own class": Median(),
    "network": neural_network.MLPRegressor(
        hidden_layer_sizes=(4,), max_iter=5, random_state=0
    ),
    "process": gaussian_process.GaussianProcessRegressor(alpha=1.0),
    "pipeline": pipeline.make_pipeline(
        preprocessing.PolynomialFeatures(1),
        preprocessing.RobustScaler(),
        linear_model.Ridge(),
    ),
}


def _data(length=60):
    days = np.arange(length)
    frames = [
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.date_range("2025-01-01", periods=length),
                "y": level + days % 7 + days / 10,
            }
        )
        for name, level in (("a", 3), ("b", 8))
    ]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(name="predictor", scope="module")
def _predictor():
    models = {
        name: forecast.regression(model, scale=False)
        for name, model in _MODELS.items()
    }
    models["ridge"] = forecast.regression()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ".*Maximum iterations")
        return forecast.Predictor(3).fit(_data(), models, windows=2)


@pytest.mark.filterwarnings("ignore:.*Maximum iterations")
def test_predictor_saves_any_estimator(predictor, tmp_path):
    path = tmp_path / "any.falak"
    predictor.save(path)
    restored = forecast.Predictor.load(path, trusted=True)
    for name in ["ensemble", *predictor.model_names]:
        pd.testing.assert_frame_equal(
            restored.predict(model=name), predictor.predict(model=name)
        )
    last = _data(61).groupby("unique_id").tail(1)
    before = predictor.predict()
    restored.update(last, refit=True)
    assert restored.predict()["origin"].min() > before["origin"].min()
    pd.testing.assert_frame_equal(predictor.predict(), before)


def test_untrusted_file_never_runs_code(predictor, tmp_path):
    path = tmp_path / "any.falak"
    predictor.save(path)
    for trusted in (False, 1, "yes"):
        with pytest.raises(ValueError, match="any.falak stores a Predictor"):
            forecast.Predictor.load(path, trusted=trusted)
    marker, trap = tmp_path / "ran", tmp_path / "trap.falak"
    forecast.save_object(_Payload(str(marker)), trap)
    with pytest.raises(ValueError, match="trusted=True"):
        forecast.Predictor.load(trap)
    with pytest.raises(ValueError, match="trusted=True"):
        forecast.load_object(trap)
    assert not marker.exists()


def test_data_only_refuses_python_objects(predictor, tmp_path):
    path = tmp_path / "strict.falak"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="estimator"):
        predictor.save(path, data_only=True)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_known_models_stay_data_only(tmp_path):
    fitted = forecast.fit_regression(_data(), forecast.regression(), horizon=2)
    path = tmp_path / "ridge.falak"
    forecast.save_regression(fitted, path)
    assert not path.read_bytes().startswith(b"FALAKOBJ")
    for trusted in (False, True):
        restored = forecast.load_regression(path, trusted=trusted)
        pd.testing.assert_frame_equal(restored.predict(), fitted.predict())


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_regression_with_functions_from_a_script(tmp_path, scale):
    def squash(design, factor):
        return np.tanh(design * factor)

    estimator = pipeline.make_pipeline(
        preprocessing.FunctionTransformer(
            functools.partial(squash, factor=scale)
        ),
        linear_model.Ridge(),
    )
    fitted = forecast.fit_regression(
        _data(), forecast.regression(estimator), horizon=2
    )
    path = tmp_path / "squash.falak"
    forecast.save_regression(path=path, fitted=fitted)
    restored = forecast.load_regression(path=path, trusted=True)
    pd.testing.assert_frame_equal(restored.predict(), fitted.predict())


def test_save_object_round_trip(tmp_path):
    path = tmp_path / "bundle"
    models = {"median": forecast.regression(Median())}
    forecast.save_object({"models": models, "rows": _data(20)}, path)
    restored = forecast.load_object(path, trusted=True)
    pd.testing.assert_frame_equal(
        forecast.predict(restored["rows"], restored["models"], horizon=2),
        forecast.predict(_data(20), models, horizon=2),
    )


def test_object_file_keeps_native_models_and_every_bit(tmp_path):
    """The guide recommends such a file for a daily job."""
    lightgbm = pytest.importorskip("lightgbm")
    learner = lightgbm.LGBMRegressor(n_estimators=9, verbose=-1)
    models = {
        "trees": forecast.regression(learner),
        "svr": forecast.model("svr"),
    }
    fitted = forecast.Predictor(3).fit(_data(), models, windows=2)
    path = tmp_path / "job.falak"
    forecast.save_object(fitted, path)
    job = forecast.load_object(path, trusted=True)
    member = job._state.members["trees"]  # pylint: disable=protected-access
    assert isinstance(
        member._estimators[0],  # pylint: disable=protected-access
        lightgbm.LGBMRegressor,
    )
    last = _data(61).groupby("unique_id").tail(1)
    for one in (fitted, job):
        one.update(last)
    for name in ("ensemble", "trees", "svr"):
        pd.testing.assert_frame_equal(
            job.predict(model=name),
            fitted.predict(model=name),
            check_exact=True,
        )


def test_unpicklable_object_keeps_the_old_file(tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"previous")
    with path.open("rb") as stream:
        with pytest.raises(TypeError, match="pickle"):
            forecast.save_object({"stream": stream}, path)
    assert path.read_bytes() == b"previous"
    with pytest.raises(FileNotFoundError):
        forecast.Predictor.load(tmp_path / "missing", trusted=True)


def test_missing_folder_is_named_before_any_work(tmp_path, monkeypatch):
    """The message shows the folder to create and no temporary file."""
    model = forecast.regression()
    fitted = forecast.fit_regression(_data(), model, horizon=2)
    predictor = forecast.Predictor(2).fit_single(_data(), model)
    folder = tmp_path / "new"
    # Large models take minutes to write, so the check has to come first.
    monkeypatch.setattr(objects.json, "dumps", None)
    for save in (
        predictor.save,
        functools.partial(predictor.save, data_only=True),
        functools.partial(forecast.save_regression, fitted),
        functools.partial(forecast.save_object, fitted),
    ):
        with pytest.raises(FileNotFoundError, match="Create it") as error:
            save(folder / "model.falak")
        assert error.value.filename == str(folder)
    assert not folder.exists()


def test_reject_wrong_and_damaged_files(tmp_path, monkeypatch):
    path = tmp_path / "model"
    forecast.save_object([1, 2], path)
    with pytest.raises(ValueError, match="Unexpected saved type list"):
        forecast.Predictor.load(path, trusted=True)
    with pytest.raises(TypeError, match="Expected a FittedRegression"):
        forecast.save_regression([1, 2], path)
    block = path.read_bytes()
    for bad, message in (
        (block[:-1], "checksum"),
        (block[:20], "Truncated"),
        (block[:5], "Truncated"),
        (b"x" * 40, "save_object"),
    ):
        path.write_bytes(bad)
        with pytest.raises(ValueError, match=message):
            forecast.load_object(path, trusted=True)

    forecast.save_object(lambda: 1, path)
    monkeypatch.setattr(objects, "_python", lambda: "3.99")
    with pytest.raises(ValueError, match="that version instead of 3.99"):
        forecast.load_object(path, trusted=True)


def test_missing_attribute_names_saved_versions(tmp_path, monkeypatch):
    path = tmp_path / "model"
    forecast.save_object(forecast.regression(), path)

    def fail(payload):
        raise AttributeError(f"moved {len(payload) > 0}")

    monkeypatch.setattr(pickle, "loads", fail)
    with pytest.raises(ValueError, match="moved True.*falak-ml "):
        forecast.load_object(path, trusted=True)


@pytest.mark.parametrize(
    ("module", "message"),
    [
        ("falak_ml._later", r"No module .* falak-ml 99\.1, .*that version of"),
        ("your_code", "^No module named 'your_code'$"),
    ],
)
def test_a_file_from_a_later_version_says_so(
    tmp_path, monkeypatch, module, message
):
    """Its code can be in a module that this version doesn't have yet."""
    path = tmp_path / "model"
    later = types.ModuleType(module)
    later.Model = type("Model", (), {"__module__": module})
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, module, later)
        patch.setattr(objects, "_version", lambda name, _: "99.1")
        forecast.save_object(later.Model(), path)
    with pytest.raises(ImportError, match=message) as caught:
        forecast.load_object(path, trusted=True)
    assert caught.value.name == module


class Newer:
    """Fails like the dates of pandas 3 do when pandas 2 opens them."""

    def __init__(self, error):
        self.error = error

    def __setstate__(self, state):
        raise state["error"]


@pytest.mark.parametrize(
    "error", [NotImplementedError("(M8, [3, 4])"), AssertionError()]
)
def test_other_pandas_version_says_what_opens_the_file(tmp_path, error):
    path = tmp_path / "model"
    forecast.save_object(Newer(error), path)
    needed = f"with pandas {pd.__version__}. It opens .*falak-ml .*pandas "
    with pytest.raises(ValueError, match=needed):
        forecast.load_object(path, trusted=True)


def test_other_numpy_version_says_what_opens_the_file(tmp_path):
    path = tmp_path / "model"
    forecast.save_object(Newer(ImportError("numpy._core")), path)
    with pytest.raises(ImportError, match="numpy._core") as caught:
        forecast.load_object(path, trusted=True)
    assert "versions that saved it: falak-ml " in caught.value.__notes__[0]


def test_empty_date_of_pandas_2(tmp_path, monkeypatch):
    """pandas 3 renamed the function that rebuilds a single NaT."""
    path = tmp_path / "date"
    payload = b"cpandas._libs.tslibs.nattype\n__nat_unpickle\n(NtR."
    monkeypatch.setattr(objects.cloudpickle, "dumps", lambda value: payload)
    forecast.save_object(pd.NaT, path)
    assert forecast.load_object(path, trusted=True) is pd.NaT


def test_serve_command_requires_trust(tmp_path, capsys):
    fitted = forecast.fit_regression(
        _data(), forecast.regression(Median()), horizon=2
    )
    path, output = tmp_path / "median.falak", tmp_path / "out.csv"
    forecast.save_regression(fitted, path)
    command = ["predict", str(path), "--output", str(output)]
    with pytest.raises(SystemExit):
        serving.main(command)
    assert "trusted" in capsys.readouterr().err
    serving.main([*command, "--trusted"])
    assert len(pd.read_csv(output)) == 4


def test_save_with_a_renamed_library_build(tmp_path, monkeypatch):
    """xgboost-cpu installs the xgboost module under another package name."""
    module = types.ModuleType("xgboost")
    module.__version__ = "9.9"
    monkeypatch.setitem(sys.modules, "xgboost", module)

    def version(name):
        if name == "xgboost":
            raise importlib.metadata.PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr(objects.importlib.metadata, "version", version)
    # pylint: disable-next=protected-access
    assert objects._versions()["xgboost"] == "9.9"
    path = tmp_path / "value.falak"
    objects.save_object({"level": 3}, path)
    assert objects.load_object(path, trusted=True) == {"level": 3}
