# SPDX-License-Identifier: SUL-1.0
"""Finds out how to ask a finished model for predictions."""

from collections import abc
import dataclasses
import inspect
import os
import pathlib
from typing import Any
import zipfile

import joblib
import numpy as np
import pandas as pd

from falak_ml import training
from falak_ml.forecast import objects
from falak_ml.forecast import onnx
from falak_ml.forecast import predictor as predictors
from falak_ml.tables import table_predictor


@dataclasses.dataclass(frozen=True, eq=False)
class Subject:
    """A model with one way to ask for predictions.

    Attributes:
        original: The model as the user passed it.
        ask: Returns the answers for a table of inputs. None if there are
            only stored predictions.
        names: Inputs that the model was trained on, if it says so.
        labels: Classes that the model knows, if it says so.
        width: Number of unnamed inputs of a model trained on an array.
    """

    original: Any
    ask: abc.Callable[[pd.DataFrame], Any] | None
    names: tuple[str, ...] | None = None
    labels: tuple | None = None
    width: int | None = None


def load(path: str | os.PathLike, trusted: bool) -> Any:
    """Opens a saved model.

    Args:
        path: File from Falak ML, joblib or pickle, or an ONNX forecaster
            written by forecast.export_onnx.
        trusted: Confirms that you trust whoever wrote the file.

    Raises:
        ValueError: The file can run code and trusted is not True.
    """
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}")
    if zipfile.is_zipfile(path) and path.suffix not in (".joblib", ".pkl"):
        return predictors.Predictor.load(path)
    if trusted is not True:
        raise ValueError(
            f"Opening {path.name} can run code that its author put inside. "
            "Pass trusted=True, or --trusted on the command line, if you "
            "trust whoever wrote it"
        )
    if path.suffix == ".onnx":
        return onnx.load_onnx(path)
    if objects.stored(path):
        return objects.load_object(path, trusted=True)
    try:
        return joblib.load(path)
    except Exception as error:
        # Old library versions fail in arbitrary ways when read back.
        raise ValueError(f"Could not open {path.name}: {error}") from error


def _falak_table(model, level: float) -> Subject:
    """Asks a TablePredictor for chances or ranges."""
    state = model._state  # pylint: disable=protected-access
    used = [item.name for item in state.columns if item.role != "ignored"]

    def numbers(frame: pd.DataFrame) -> pd.DataFrame:
        """Adds ranges when enough rows were held out in training."""
        try:
            return model.predict_range(frame, level=level)
        except ValueError:
            return model.predict(frame).to_frame("prediction")

    if state.answers.classes:
        return Subject(
            model, model.predict_chances, tuple(used), state.answers.labels
        )
    return Subject(model, numbers, tuple(used))


def _falak_fitted(model: training.FittedModel) -> Subject:
    """Asks the estimator behind a model from falak-ml train."""
    names = list(model.features)
    inner = _estimator(model.model)

    def numbers(frame: pd.DataFrame) -> Any:
        return inner.ask(frame[names].to_numpy(dtype=float))

    return Subject(model, numbers, model.features, inner.labels)


def _estimator(model) -> Subject:
    """Asks a scikit-learn style model for chances, or else predictions."""
    ask = getattr(model, "predict_proba", None) or model.predict
    labels = getattr(model, "classes_", None)
    if labels is not None:
        labels = tuple(np.asarray(labels).ravel().tolist())
    for key in ("feature_names_in_", "feature_names_"):
        names = getattr(model, key, None)
        if names is not None:
            return Subject(model, ask, tuple(names), labels)
    width = getattr(model, "n_features_in_", None)
    return Subject(model, ask, None, labels, width)


def wrap(model: Any, level: float) -> Subject:
    """Chooses how to ask a model for predictions about a table."""
    if isinstance(model, table_predictor.TablePredictor):
        return _falak_table(model, level)
    if isinstance(model, training.FittedModel):
        return _falak_fitted(model)
    if hasattr(model, "predict"):
        return _estimator(model)
    if callable(model):
        return Subject(model, model)
    raise ValueError(
        "Expected a fitted model with predict, a function, a saved model or "
        f"a table of predictions, not {type(model).__name__}"
    )


def stored(predictions: Any) -> Subject | None:
    """Recognizes predictions that were made earlier."""
    if isinstance(predictions, (pd.DataFrame, pd.Series, np.ndarray, list)):
        return Subject(predictions, None)
    return None


@dataclasses.dataclass(frozen=True, eq=False)
class Forecaster:
    """A model that turns history into forecasts.

    Attributes:
        original: The model as the user passed it.
        ask: Takes history, future and freq like the models of
            forecast.backtest.
        since: First date that the model has not been trained on, if it is
            already fitted.
        horizon: Number of periods that a fitted model always forecasts.
    """

    original: Any
    ask: abc.Callable[..., pd.DataFrame]
    since: pd.Timestamp | None = None
    horizon: int | None = None


def _aligned(result: Any, future: pd.DataFrame) -> pd.DataFrame:
    """Puts forecasts without keys next to the dates that were asked for."""
    keys = ["unique_id", "ds"]
    if isinstance(result, pd.DataFrame) and set(keys).issubset(result):
        return result
    if isinstance(result, pd.DataFrame):
        kept = result.reset_index(drop=True)
    else:
        kept = pd.DataFrame({"prediction": np.asarray(result).ravel()})
    if len(kept) != len(future):
        raise ValueError(
            f"Expected {len(future)} forecasts, one per item and date, and "
            f"received {len(kept)}"
        )
    return pd.concat([future[keys].reset_index(drop=True), kept], axis=1)


def _function(model: abc.Callable) -> abc.Callable:
    """Calls a function with as many arguments as it takes."""
    parameters = inspect.signature(model).parameters
    places = [
        name
        for name, item in parameters.items()
        if item.kind in (item.POSITIONAL_ONLY, item.POSITIONAL_OR_KEYWORD)
        and item.default is item.empty
    ]
    counts = len(places) > 1 and places[1] in ("horizon", "h", "steps")

    def ask(history, future, *, freq):
        """Passes on what the function asks for."""
        extra = {"freq": freq} if "freq" in parameters else {}
        if counts:
            second = [future["ds"].nunique()]
        else:
            second = [future] * (len(places) - 1)
        return _aligned(model(history, *second, **extra), future)

    return ask


def forecasts(model: Any) -> bool:
    """Whether a model can only be a forecaster."""
    return isinstance(model, (predictors.Predictor, onnx.ONNXForecaster))


def forecaster(model: Any) -> Forecaster:
    """Chooses how to ask a model for forecasts from a history."""
    if isinstance(model, predictors.Predictor):
        return Forecaster(
            model,
            lambda history, future, *, freq: model.predict_panel(
                history,
                # Dates come from the history unless inputs are planned.
                future if "known_at" in future else None,
                models="ensemble",
            ),
            model.origin,
            model.make_future_dataframe()["ds"].nunique(),
        )
    if isinstance(model, onnx.ONNXForecaster):
        return Forecaster(
            model,
            lambda history, future, *, freq: model.predict(history),
            model.cutoff,
            model.horizon,
        )
    if callable(model):
        return Forecaster(model, _function(model))
    raise ValueError(
        "Expected a function that turns history into forecasts, a fitted "
        f"Predictor or an ONNX forecaster, not {type(model).__name__}"
    )
