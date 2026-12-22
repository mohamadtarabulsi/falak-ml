# SPDX-License-Identifier: SUL-1.0
"""Turns the names and models a user asks for into methods to compare."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.groups import _methods

_COUNT_NAMES = ("n_clusters", "n_components")


def models() -> pd.DataFrame:
    """Lists the ways to find groups that can be picked by name."""
    rows = [
        {
            "name": name,
            "description": method.text,
            "extra": "",
            "default": method.default,
        }
        for name, method in _methods.METHODS.items()
    ]
    return pd.DataFrame(rows)


def _count_name(model: Any) -> str | None:
    """Returns the setting of a clusterer that holds the number of groups."""
    settings = model.get_params()
    return next((name for name in _COUNT_NAMES if name in settings), None)


def _seeded(model: Any, seed: int, **settings) -> Any:
    """Copies an unfitted clusterer and fixes its random choices."""
    if model.get_params().get("random_state", 0) is None:
        settings["random_state"] = seed
    return base.clone(model).set_params(**settings)


def _clusterer(model: Any) -> _methods.Method:
    """Wraps a scikit-learn clusterer, which is never changed itself."""
    name = _count_name(model)

    def start(points: np.ndarray, seed: int) -> _methods.Cut:
        def cut(groups: int) -> _methods.Split:
            settings = {name: groups} if name else {}
            copy = _seeded(model, seed, **settings)
            labels = np.asarray(copy.fit_predict(points))
            return _methods.Split(labels, getattr(copy, "predict", None))

        return cut

    return _methods.Method(start, "Your model", counts=name is not None)


def _function(divide: abc.Callable) -> _methods.Method:
    """Wraps a function that takes points and the number of groups."""

    def start(points: np.ndarray, seed: int) -> _methods.Cut:
        del seed
        return lambda groups: _methods.Split(
            np.asarray(divide(points.copy(), groups))
        )

    return _methods.Method(start, "Your function")


def _own(name: str, model: Any) -> _methods.Method:
    """Accepts a scikit-learn clusterer or a function."""
    if hasattr(model, "fit_predict") and hasattr(model, "get_params"):
        return _clusterer(model)
    if callable(model) and not isinstance(model, type):
        return _function(model)
    raise ValueError(
        f"Expected {name!r} to be a scikit-learn clusterer such as "
        "KMeans(), or a function that takes points and a number of groups "
        "and returns one group per point"
    )


def _named(names: abc.Iterable[str]) -> dict[str, _methods.Method]:
    """Looks up methods in the catalog."""
    names = [names] if isinstance(names, str) else list(names)
    unknown = [name for name in names if name not in _methods.METHODS]
    if unknown or not names:
        raise ValueError(
            f"Unknown models {unknown}. Pick from {list(_methods.METHODS)}"
        )
    return {name: _methods.METHODS[name] for name in names}


def _default(exact: bool) -> dict[str, _methods.Method]:
    """Returns the default set, without those that pick their own number."""
    return {
        name: method
        for name, method in _methods.METHODS.items()
        if method.default and (method.counts or not exact)
    }


def _check(name: str, method: _methods.Method, kind: str, exact: bool):
    """Stops if a method doesn't suit the data or the fixed number."""
    if method.view != "columns" and kind != "series":
        raise ValueError(f"{name!r} compares curves, so it needs series")
    if exact and not method.counts:
        raise ValueError(
            f"{name!r} decides the number of groups itself. Leave out "
            "groups or pick another model"
        )


def choose(asked: Any, kind: str, exact: bool) -> dict[str, _methods.Method]:
    """Returns the methods to compare.

    Args:
        asked: None for the default set, names, or own models by name.
        kind: table, series or transactions.
        exact: Whether the user fixed the number of groups.
    """
    if asked is None:
        return _default(exact)
    if isinstance(asked, abc.Mapping):
        chosen = {name: _own(name, model) for name, model in asked.items()}
    else:
        chosen = _named(asked)
    for name, method in chosen.items():
        _check(name, method, kind, exact)
    return chosen
