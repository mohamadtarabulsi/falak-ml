# SPDX-License-Identifier: SUL-1.0
"""Trains tree models on all processors or on the GPUs of this computer."""

from collections import abc
import contextlib
import multiprocessing
import os
from typing import Any
import warnings

import joblib

from falak_ml import _native
from falak_ml.forecast import _devices

_THREADS = {
    "lightgbm": "num_threads",
    "xgboost": "n_jobs",
    "catboost": "thread_count",
}
_NAMES = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost"}
# LightGBM and XGBoost wait for their threads thousands of times per tree. If
# another program needs the same processors, that takes many times longer
# than one thread, so smaller tables, which take about a second, use one.
_CELLS = 1_000_000
# What each library offers where its usual package has no GPU support.
_BUILDS = {
    "lightgbm": (
        "Install a build with CUDA on Linux, such as the lightgbm package "
        "from conda-forge."
    ),
    "xgboost": "Replace the package xgboost-cpu with xgboost.",
    "catboost": "Install the catboost package from PyPI on Linux or Windows.",
}


# Words in the messages of the libraries. CatBoost has its own on macOS.
_SIGNS = ("cuda", "opencl", "gpu support", "task type [gpu]")


class GPUError(RuntimeError):
    """A tree library cannot use the GPU that it was asked to use."""


def threads(engine: str, cells: int) -> int:
    """Returns how many processors one tree model may use.

    OMP_NUM_THREADS and a joblib.parallel_config set by the caller take
    priority. A process that a parallel program started uses one.

    Args:
        engine: One of lightgbm, xgboost or catboost.
        cells: Rows times columns of the training table.
    """
    small = cells < _CELLS and engine != "catboost"
    if small or multiprocessing.parent_process() is not None:
        return 1
    limit = os.environ.get("OMP_NUM_THREADS", "")
    if limit.isdecimal() and int(limit):
        return int(limit)
    _, jobs = joblib.parallel.get_active_backend()
    if jobs in (None, 1):
        return joblib.cpu_count()
    return joblib.effective_n_jobs(jobs)


def on_processors(engine: str, cells: int) -> dict[str, Any]:
    """Returns the arguments that train one model on the processors.

    LightGBM otherwise times two ways to build histograms and keeps the
    faster one, which may change the last digits between two runs.
    """
    result: dict[str, Any] = {_THREADS[engine]: threads(engine, cells)}
    if engine == "lightgbm":
        result.update(deterministic=True, force_col_wise=True)
    return result


def check(devices: int | str, device: str | None) -> None:
    """Raises an error for a device that no tree library can use."""
    devices, device = _devices.choose(devices, device)
    if device not in ("cpu", "cuda", "auto"):
        raise ValueError(
            f"Tree models train on 'cpu', 'cuda' or 'auto', not {device!r}"
        )
    if device == "cpu" and devices not in (1, "all"):
        raise ValueError(
            "devices counts GPUs for tree models. Without a GPU, one model "
            "already uses every processor."
        )


def arguments(
    engine: str,
    cells: int,
    devices: int | str = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Returns the arguments that place one model on the chosen devices.

    Args:
        engine: One of lightgbm, xgboost or catboost.
        cells: Rows times columns of the training table.
        devices: "all" or a number of GPUs.
        device: cpu, cuda or auto, which uses a GPU if there is one.

    Returns:
        Arguments in the words of the engine.

    Raises:
        GPUError: If a GPU was named, but this computer has none.
        ValueError: If this computer has fewer GPUs than requested.
    """
    devices, device = _devices.choose(devices, device)
    if device == "cpu":
        return on_processors(engine, cells)
    found = _devices.gpus()
    if device == "cuda" and not found:
        raise GPUError(_no_gpu(engine))
    names = _devices.names(device, devices, found)
    if names == ["cpu"]:
        return on_processors(engine, cells)
    return on_processors(engine, cells) | _on_gpus(engine, len(names))


def _on_gpus(engine: str, count: int) -> dict[str, Any]:
    """Names the first GPUs that this process can see."""
    if engine == "lightgbm":
        return {"device_type": "cuda", "num_gpu": count}
    if engine == "catboost":
        ids = ":".join(map(str, range(count)))
        return {"task_type": "GPU", "devices": ids}
    if count > 1:
        warnings.warn(
            "XGBoost trains one model on one GPU. The other GPUs stay free. "
            "LightGBM and CatBoost can use several.",
            stacklevel=2,
        )
    _needs_gpu()
    return {"device": "cuda"}


def _needs_gpu() -> None:
    """Raises an error where XGBoost would only warn and use a processor."""
    if not _devices.gpus():
        raise GPUError(_no_gpu("xgboost"))
    library = _native.load("xgboost")
    if not library.build_info().get("USE_CUDA"):
        raise GPUError(_no_support("xgboost"))


def _no_gpu(engine: str) -> str:
    """Says how to train without a GPU."""
    return (
        f"{_NAMES[engine]} found no NVIDIA GPU on this computer. "
        "Use device='cpu'."
    )


def _no_support(engine: str) -> str:
    """Says which package trains on a GPU."""
    return (
        f"The installed {_NAMES[engine]} cannot train on this GPU. "
        f"{_BUILDS[engine]} Or use device='cpu'."
    )


def _engine(estimator: Any) -> str | None:
    """Returns the library of a tree model that asks for a GPU."""
    if steps := getattr(estimator, "steps", None):
        estimator = steps[-1][1]
    engine = type(estimator).__module__.partition(".")[0]
    if engine not in _NAMES:
        return None
    params = estimator.get_params()
    wishes = [
        str(params.get(name) or "").lower()
        for name in ("device", "device_type", "task_type")
    ]
    asked = any(wish.startswith(("cuda", "gpu")) for wish in wishes)
    return engine if asked else None


@contextlib.contextmanager
def explained(engine: str) -> abc.Iterator[None]:
    """Turns the messages of a library without GPU support into advice."""
    try:
        yield
    except Exception as error:
        text = str(error).lower()
        if any(sign in text for sign in _SIGNS):
            raise GPUError(
                f"{_no_support(engine)} Its message was: {error}"
            ) from error
        raise


def fitting(estimator: Any) -> abc.Callable[..., Any]:
    """Returns the fit method, with advice if the estimator wants a GPU."""
    engine = _engine(estimator)
    if engine is None:
        return estimator.fit

    def fit(*args: Any, **kwargs: Any) -> Any:
        if engine == "xgboost":
            _needs_gpu()
        with explained(engine):
            return estimator.fit(*args, **kwargs)

    return fit
