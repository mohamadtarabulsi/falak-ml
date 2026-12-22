# SPDX-License-Identifier: SUL-1.0
"""Lists the models that can estimate when something happens."""

from collections import abc
import dataclasses
import importlib.util
import inspect
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.survival import _boosted
from falak_ml.survival import _cox
from falak_ml.survival import _curves
from falak_ml.survival import _forest
from falak_ml.survival import _hazards
from falak_ml.survival import _parametric

BASELINE = "kaplan_meier"
_RESERVED = (BASELINE, "ensemble")


class SameForAll(base.BaseEstimator):
    """Gives every row the curve of all training rows together."""

    def fit(self, inputs: pd.DataFrame, rows: np.ndarray) -> "SameForAll":
        """Counts events and rows at risk over time."""
        del inputs
        found = _curves.steps(rows)
        self.times_ = found.times
        self.shares_ = np.cumprod(1 - found.events / found.exposed)
        return self

    def predict_survival(
        self, inputs: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        """Returns the same curve for every row."""
        curve = _curves.lookup(self.times_, self.shares_, times, 1.0)
        return np.tile(curve, (len(inputs), 1))


class Custom(base.BaseEstimator):
    """Fits a model or function supplied by the user."""

    def __init__(self, model: Any):
        self.model = model

    def fit(self, inputs: pd.DataFrame, rows: np.ndarray) -> "Custom":
        """Passes the inputs, the time watched and whether it happened."""
        entry, durations, happened = rows.T
        options = {}
        function = getattr(self.model, "fit", self.model)
        if (entry > 0).any():
            if "entry" not in inspect.signature(function).parameters:
                raise ValueError("The model has no entry argument for fit")
            options["entry"] = np.maximum(entry, 0)
        fitted = function(inputs, durations, happened > 0, **options)
        self.fitted_ = self.model if hasattr(self.model, "fit") else fitted
        return self

    def predict_survival(
        self, inputs: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        """Asks the fitted model or function for its curves."""
        predict = getattr(self.fitted_, "predict_survival", self.fitted_)
        return predict(inputs, times)


@dataclasses.dataclass(frozen=True)
class _Entry:
    """A named model with the library it uses and how to install it."""

    name: str
    about: str
    build: abc.Callable[[], base.BaseEstimator]
    default: bool = True
    library: str = ""
    needs: str = ""


def _shaped(shape: str) -> abc.Callable[[], base.BaseEstimator]:
    return lambda: _parametric.Parametric(shape)


def _grown(library: str) -> abc.Callable[[], base.BaseEstimator]:
    return lambda: _hazards.DiscreteTime(_boosted.library(library))


_EXTRA = "falak-ml[tables]"
_ENTRIES = (
    _Entry(BASELINE, "The same curve for every row", SameForAll),
    _Entry("cox", "Each input multiplies a shared risk", _cox.Cox),
    _Entry(
        "weibull",
        "Each input stretches time, as with wear",
        _shaped("weibull"),
    ),
    _Entry(
        "log_normal",
        "Each input stretches time, and risk rises, then falls",
        _shaped("log_normal"),
    ),
    _Entry(
        "log_logistic",
        "Like log_normal with more very late events",
        _shaped("log_logistic"),
        default=False,
    ),
    _Entry(
        "forest",
        "Curves of similar rows, grouped by random trees",
        _forest.SurvivalForest,
    ),
    _Entry(
        "boosted",
        "Boosted trees that predict one period after another",
        lambda: _hazards.DiscreteTime(_boosted.trees()),
    ),
    _Entry(
        "lightgbm",
        "Like boosted, with LightGBM",
        _grown("lightgbm"),
        library="lightgbm",
        needs=_EXTRA,
    ),
    _Entry(
        "catboost",
        "Like boosted, with CatBoost",
        _grown("catboost"),
        default=False,
        library="catboost",
        needs=_EXTRA,
    ),
    _Entry(
        "xgboost",
        "Like boosted, with XGBoost",
        _grown("xgboost"),
        default=False,
        library="xgboost",
        needs="xgboost>=3,<4",
    ),
)


def _installed(entry: _Entry) -> bool:
    return not entry.library or bool(importlib.util.find_spec(entry.library))


def models() -> pd.DataFrame:
    """Lists the models to choose from by name.

    Returns:
        One row per model with a description, what to install for it, whether
        that is installed and whether fit compares it by default.
    """
    return pd.DataFrame(
        [
            {
                "name": entry.name,
                "about": entry.about,
                "needs": entry.needs,
                "installed": _installed(entry),
                "default": entry.default,
            }
            for entry in _ENTRIES
        ]
    )


def _named(name: str) -> base.BaseEstimator:
    """Builds one model of the catalog."""
    found = {entry.name: entry for entry in _ENTRIES}
    if name not in found:
        raise ValueError(f"Unknown model {name!r}. Choose from {list(found)}")
    entry = found[name]
    if not _installed(entry):
        raise ImportError(
            f"{name} needs {entry.library}. Run python -m pip install "
            f"{entry.needs!r}"
        )
    return entry.build()


def _wrapped(name: str, model: Any) -> base.BaseEstimator:
    """Accepts names, classifiers, objects with curves and functions."""
    if isinstance(model, str):
        return _named(model)
    if hasattr(model, "fit") and hasattr(model, "predict_survival"):
        return Custom(model)
    if hasattr(model, "fit") and hasattr(model, "predict_proba"):
        return _hazards.DiscreteTime(model)
    if callable(model) and not hasattr(model, "fit"):
        return Custom(model)
    raise ValueError(
        f"{name!r} must be a name from models(), a classifier with "
        "predict_proba, an object with fit and predict_survival, or a "
        "function that returns one"
    )


def _defaults() -> list[str]:
    """Names the installed models that are compared by default."""
    return [e.name for e in _ENTRIES if e.default and _installed(e)]


def lineup(
    chosen: abc.Mapping[str, Any] | abc.Iterable[str] | None,
) -> dict[str, base.BaseEstimator]:
    """Returns fresh models by name, starting with the baseline."""
    if chosen is None:
        chosen = _defaults()
    if isinstance(chosen, str):
        chosen = [chosen]
    if isinstance(chosen, abc.Mapping):
        if set(chosen).intersection(_RESERVED):
            raise ValueError(f"The names {_RESERVED} are taken")
        built = {name: _wrapped(name, item) for name, item in chosen.items()}
    else:
        built = {name: _named(name) for name in chosen}
    if not set(built).difference([BASELINE]):
        raise ValueError("Choose at least one model besides kaplan_meier")
    return {BASELINE: SameForAll()} | built
