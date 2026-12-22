# SPDX-License-Identifier: SUL-1.0
"""Tracks fitted panel regressions as data-only MLflow models."""

from collections import abc
import contextlib
import dataclasses
import importlib
from importlib import metadata
import math
import numbers
from pathlib import Path
import re
import tempfile
from typing import Any

import pandas as pd

from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.persistence import load_regression, save_regression

_ARCHIVE = "model.falak"


def _tracking() -> Any:
    """Imports the optional client only when tracking is requested."""
    try:
        return importlib.import_module("mlflow")
    except ImportError as exc:
        raise ImportError("Install falak-ml[mlflow]") from exc


@dataclasses.dataclass(frozen=True)
class _ForecastModel:
    """Applies the fitted forecast grid and release checks to each request."""

    fitted: FittedRegression

    def predict(self, model_input: pd.DataFrame) -> pd.DataFrame:
        """Accepts only an in-memory future panel at the fitted horizon."""
        if not isinstance(model_input, pd.DataFrame):
            raise TypeError("Supply the future panel as a pandas DataFrame")
        return self.fitted.predict(future=model_input)


def _load_pyfunc(data_path: str) -> _ForecastModel:
    """Loads the native archive through MLflow's loader module protocol."""
    return _ForecastModel(load_regression(data_path))


def _scores(metrics: abc.Mapping[str, float] | None) -> dict[str, float]:
    """Validates scores before a new run or model is created."""
    if metrics is None:
        return {}
    if not isinstance(metrics, abc.Mapping):
        raise TypeError("metrics must map names to finite numbers")
    scores = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Expected a nonempty metric name")
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(value)
        ):
            raise ValueError("Expected finite numeric metrics")
        scores[key] = float(value)
    return scores


def log_mlflow(
    fitted: FittedRegression,
    *,
    name: str = "forecast",
    metrics: abc.Mapping[str, float] | None = None,
) -> Any:
    """Logs a native regression and optional scores to MLflow.

    Uses the active run when available. Otherwise opens and closes one run
    using the configured tracking URI and experiment. The model contains
    fitted coefficients and series state, including recent observations.

    Args:
        fitted: A fitted regression supported by save_regression.
        name: Logged model name within the experiment.
        metrics: Optional evaluation scores linked to the model and run.

    Returns:
        MLflow ModelInfo with model_uri, model_id and run_id.
    """
    if not isinstance(fitted, FittedRegression):
        raise TypeError("Expected a fitted regression")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a nonempty model name")
    scores = _scores(metrics)
    tracking = _tracking()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / _ARCHIVE
        save_regression(fitted, path, data_only=True)
        run = (
            contextlib.nullcontext()
            if tracking.active_run() is not None
            else tracking.start_run()
        )
        with run:
            info = tracking.pyfunc.log_model(
                name=name,
                loader_module=__name__,
                data_path=str(path),
                pip_requirements=[
                    "falak-ml[forecast]==" + metadata.version("falak-ml"),
                    f"mlflow-skinny=={tracking.__version__}",
                ],
                params={
                    "origin": fitted.origin.isoformat(),
                    "estimators": str(len(fitted.training_rows)),
                },
                metadata={"training_rows": list(fitted.training_rows)},
            )
            if scores:
                tracking.log_metrics(
                    scores, model_id=info.model_id, synchronous=True
                )
            return info


def load_mlflow(model_uri: str) -> FittedRegression:
    """Restores a native regression from its logged MLflow model URI.

    Args:
        model_uri: The models:/m-... URI returned by log_mlflow. Use a
            trusted MLflow tracking server and artifact store.

    Returns:
        A fitted regression loaded from the single native archive. No
        model-supplied Python module or serialized Python object is loaded.

    Raises:
        ValueError: For an invalid URI or unexpected archive.
    """
    if not isinstance(model_uri, str) or not re.fullmatch(
        r"models:/m-[a-zA-Z0-9_-]+", model_uri
    ):
        raise ValueError("Expected the models:/m-... URI from log_mlflow")
    tracking = _tracking()
    model = tracking.get_logged_model(model_uri.removeprefix("models:/"))
    location = model.artifact_location.rstrip("/")
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(
            tracking.artifacts.download_artifacts(
                artifact_uri=f"{location}/data/{_ARCHIVE}",
                dst_path=directory,
            )
        )
        if (
            archive.name != _ARCHIVE
            or not archive.is_file()
            or not archive.resolve().is_relative_to(Path(directory).resolve())
        ):
            raise ValueError("Expected the downloaded Falak archive")
        return load_regression(archive)
