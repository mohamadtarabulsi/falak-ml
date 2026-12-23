# SPDX-License-Identifier: SUL-1.0
"""Checks where tree models train and what they say without a GPU."""

import types

import joblib
import numpy as np
import pandas as pd
import pytest

from falak_ml import _native
from falak_ml.forecast import _devices
from falak_ml.forecast import _tree_devices
from falak_ml.forecast import boosting
from falak_ml.forecast import fitted
from falak_ml.forecast import regression

ENGINES = ("lightgbm", "xgboost", "catboost")
BIG = 10_000_000


@pytest.fixture(autouse=True)
def _own_threads(monkeypatch):
    """Ignores the thread limit of the test run."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)


def _panel(size=90):
    """Returns two noisy weekly patterns."""
    dates = pd.date_range("2024-01-01", periods=size)
    noise = np.random.default_rng(3).normal(size=(2, size))
    pattern = 10 + 3 * (np.arange(size) % 7)
    return pd.concat(
        pd.DataFrame({"unique_id": name, "ds": dates, "y": pattern + row})
        for name, row in zip("ab", noise)
    )


def _gpus(monkeypatch, count, *, built=True):
    """Pretends that this computer has GPUs and an XGBoost that uses them."""
    monkeypatch.setattr(_devices, "gpus", lambda: count)
    library = types.SimpleNamespace(build_info=lambda: {"USE_CUDA": built})
    monkeypatch.setattr(_native, "load", lambda name: library)


def test_threads_follow_size_and_limits(monkeypatch):
    """Small tables use one thread, and a limit of the caller counts."""
    monkeypatch.setattr(joblib, "cpu_count", lambda: 6)
    assert _tree_devices.threads("lightgbm", BIG) == 6
    assert _tree_devices.threads("lightgbm", 5000) == 1
    # CatBoost threads sleep while they wait.
    assert _tree_devices.threads("catboost", 5000) == 6
    with joblib.parallel_config(n_jobs=2):
        assert _tree_devices.threads("xgboost", BIG) == 2
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert _tree_devices.threads("xgboost", BIG) == 3


@pytest.mark.parametrize("engine", ENGINES)
def test_threads_do_not_change_forecasts(monkeypatch, engine):
    """Two threads and one thread grow the same trees."""
    pytest.importorskip(engine)
    options = dict(validation_size=14, rounds=12, depth=3, horizon=3)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    single = boosting.fit_boosted_regression(_panel(), engine, **options)
    monkeypatch.setattr(_tree_devices, "_CELLS", 1)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    double = boosting.fit_boosted_regression(_panel(), engine, **options)
    pd.testing.assert_frame_equal(
        single.fitted.predict(), double.fitted.predict(), check_exact=True
    )


def test_every_gpu_in_the_words_of_the_engine(monkeypatch):
    """LightGBM and CatBoost share a model between GPUs."""
    _gpus(monkeypatch, 3)
    result = _tree_devices.arguments("lightgbm", BIG, "all")
    assert result["device_type"] == "cuda" and result["num_gpu"] == 3
    result = _tree_devices.arguments("catboost", BIG, 2)
    assert result["task_type"] == "GPU" and result["devices"] == "0:1"
    with pytest.warns(UserWarning, match="one model on one GPU"):
        result = _tree_devices.arguments("xgboost", BIG, "all")
    assert result["device"] == "cuda"
    with pytest.raises(ValueError, match="only 3"):
        _tree_devices.arguments("lightgbm", BIG, 4)


@pytest.mark.parametrize("engine", ENGINES)
def test_auto_without_a_gpu(monkeypatch, engine):
    """A wish for any GPU falls back to the processor, a named GPU fails."""
    _gpus(monkeypatch, 0)
    expected = _tree_devices.on_processors(engine, BIG)
    assert _tree_devices.arguments(engine, BIG, 1, "auto") == expected
    with pytest.raises(_tree_devices.GPUError, match="found no NVIDIA GPU"):
        _tree_devices.arguments(engine, BIG, 1, "cuda")


def test_xgboost_without_cuda_does_not_train_on_a_processor(monkeypatch):
    """XGBoost itself would only warn."""
    _gpus(monkeypatch, 1, built=False)
    with pytest.raises(_tree_devices.GPUError, match="xgboost-cpu"):
        _tree_devices.arguments("xgboost", BIG, 1, "cuda")


@pytest.mark.parametrize(
    "devices, device, message",
    [(1, "mps", "'cpu', 'cuda' or 'auto'"), (2, "cpu", "counts GPUs")],
)
def test_wrong_devices(devices, device, message):
    """Reports a wish that no tree library can meet before any work."""
    with pytest.raises(ValueError, match=message):
        boosting.fit_boosted_regression(
            _panel(), validation_size=14, devices=devices, device=device
        )


@pytest.mark.skipif(_devices.gpus() > 0, reason="needs a computer without GPU")
@pytest.mark.parametrize(
    "engine, name, options",
    [
        ("lightgbm", "LGBMRegressor", {"device_type": "cuda"}),
        ("xgboost", "XGBRegressor", {"device": "cuda"}),
    ],
)
def test_own_estimator_without_a_gpu(engine, name, options):
    """An estimator that asks for a GPU gives advice, never a silent switch."""
    library = pytest.importorskip(engine)
    model = regression(getattr(library, name)(**options), lags=(1,))
    with pytest.raises(_tree_devices.GPUError, match="device='cpu'"):
        fitted.fit_regression(_panel(), model, horizon=1, freq="D")


@pytest.mark.skipif(_devices.gpus() > 0, reason="needs a computer without GPU")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("size", [14, 0])
def test_boosting_without_a_gpu(engine, size):
    """A fit on all rows asks for the same GPU as a fit with validation."""
    pytest.importorskip(engine)
    with pytest.raises(_tree_devices.GPUError, match="found no NVIDIA GPU"):
        boosting.fit_boosted_regression(
            _panel(), engine, validation_size=size, device="cuda"
        )


@pytest.mark.skipif(_devices.gpus() > 0, reason="needs a computer without GPU")
def test_catboost_without_a_gpu():
    """CatBoost speaks of a driver version, so say what to do."""
    catboost = pytest.importorskip("catboost")
    model = catboost.CatBoostRegressor(task_type="GPU", verbose=False)
    inputs = np.arange(20.0).reshape(10, 2)
    with pytest.raises(_tree_devices.GPUError, match="device='cpu'"):
        _tree_devices.fitting(model)(inputs, inputs[:, 0])


def test_other_errors_stay_as_they_are():
    """Only messages about GPU support are rewritten."""
    with pytest.raises(ZeroDivisionError):
        with _tree_devices.explained("lightgbm"):
            raise ZeroDivisionError("rows")
