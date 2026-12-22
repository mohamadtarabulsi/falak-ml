# SPDX-License-Identifier: SUL-1.0
"""Fixed, bounded training recipes for saved tabular boosters."""

import dataclasses
import math
from typing import Any

from sklearn import ensemble

from falak_ml.forecast import _tree_tables
from falak_ml.forecast._tabular_learners import _WeightedBooster
from falak_ml.forecast.search_presets import _BOOSTERS
from falak_ml.forecast.search_presets import _Booster
from falak_ml.forecast.search_presets import _constructors

_BUILTINS = {
    "gradient_boosting": ensemble.GradientBoostingRegressor,
    "hist_gradient_boosting": ensemble.HistGradientBoostingRegressor,
}
_FIXED = {
    "gradient_boosting": {},
    "hist_gradient_boosting": {},
    "lightgbm": {
        "n_jobs": 1,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    },
    "xgboost": {"n_jobs": 1, "tree_method": "hist"},
    "catboost": {
        "thread_count": 1,
        "verbose": False,
        "allow_writing_files": False,
    },
}
_INTEGER = {
    "n_estimators": (1, 256),
    "iterations": (1, 256),
    "max_iter": (1, 256),
    "max_depth": (1, 8),
    "depth": (1, 8),
    "random_state": (0, 2**32 - 1),
    "random_seed": (0, 2**32 - 1),
    "num_leaves": (2, 256),
    "min_child_samples": (1, 1000),
    "min_samples_leaf": (1, 1000),
}
_POSITIVE = {
    "learning_rate": 1,
    "l2_leaf_reg": 100,
    "l2_regularization": 10,
    "min_child_weight": 100,
    "subsample": 1,
}
_COMMON = {"random_state", "n_estimators", "max_depth", "learning_rate"}
_VARIABLE = {
    "gradient_boosting": _COMMON,
    "hist_gradient_boosting": {
        "random_state",
        "max_iter",
        "max_depth",
        "learning_rate",
        "min_samples_leaf",
        "early_stopping",
    },
    "lightgbm": _COMMON | {"num_leaves", "min_child_samples"},
    "xgboost": _COMMON,
    "catboost": {"random_seed", "iterations", "depth", "learning_rate"},
}
_EXTRA = {
    "gradient_boosting": {"min_samples_leaf"},
    "hist_gradient_boosting": {"l2_regularization", "loss"},
    "xgboost": {"min_child_weight", "subsample"},
    "catboost": {"l2_leaf_reg"},
}


@dataclasses.dataclass(frozen=True)
class _Factory:
    """Defers optional imports until fitting, even after a second export."""

    family: str

    def __call__(self, **params):
        return _constructors((self.family,))[self.family](**params)


def _accepted(name: str, value: Any, family: str) -> bool:
    """Rejects implicit boolean-to-integer and nonfinite parameter values."""
    # pylint: disable=unidiomatic-typecheck
    if family == "hist_gradient_boosting":
        if name == "max_depth" and value is None:
            # The leaf limit independently bounds this estimator's depth.
            return True
        if name == "early_stopping":
            return type(value) is bool or (
                type(value) is str and value == "auto"
            )
        if name == "loss":
            # Other losses can forecast on a different scale than the leaves.
            return type(value) is str and value == "absolute_error"
    fixed = _FIXED[family]
    if name in fixed:
        return type(value) is type(fixed[name]) and value == fixed[name]
    if name in _INTEGER:
        low, high = _INTEGER[name]
        return type(value) is int and low <= value <= high
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and 0 < value <= _POSITIVE[name]
    )


def _range(name: str) -> str:
    """Words the accepted values of a number for an error."""
    if name in _INTEGER:
        low, high = _INTEGER[name]
        return f" (expected a whole number from {low} to {high})"
    if name in _POSITIVE:
        return f" (expected above 0 and at most {_POSITIVE[name]})"
    return ""


def _check(params: dict, family: str) -> None:
    """Requires the exact settings of a family, each within its range."""
    keys = _VARIABLE[family] | _FIXED[family].keys()
    message = f"Unsupported {family} objective or parameters"
    if not keys <= set(params) <= keys | _EXTRA.get(family, set()):
        raise ValueError(message)
    wrong = [k for k, v in params.items() if not _accepted(k, v, family)]
    if wrong:
        found = ", ".join(f"{k}={params[k]!r}{_range(k)}" for k in wrong)
        raise ValueError(f"{message}: {found}")


def restore(info: dict) -> Any:
    """Builds a fresh estimator using only recognized Falak recipes."""
    if not isinstance(info, dict) or set(info) != {
        "family",
        "parameters",
        "weighted",
    }:
        raise ValueError("Invalid booster recipe")
    family, params, weighted = (
        info["family"],
        info["parameters"],
        info["weighted"],
    )
    if (
        not isinstance(family, str)
        or family not in _FIXED
        or not isinstance(weighted, bool)
        or (family in _BUILTINS and weighted)
        or not isinstance(params, dict)
    ):
        raise ValueError("Invalid booster family or wrapper")
    _check(params, family)
    if family == "hist_gradient_boosting":
        return ensemble.HistGradientBoostingRegressor(
            max_leaf_nodes=_tree_tables.HISTOGRAM_LEAVES, **params
        )
    if family in _BUILTINS:
        return _BUILTINS[family](**params)
    wrapper = _WeightedBooster if weighted else _Booster
    return wrapper(_Factory(family), params.copy())


def describe(estimator: Any) -> dict | None:
    """Exports exact learner types with identity-link numerical objectives."""
    # pylint: disable=unidiomatic-typecheck
    weighted = type(estimator) is _WeightedBooster
    if weighted or type(estimator) is _Booster:
        constructor = estimator.constructor
        if type(constructor) is _Factory:
            family = constructor.family
        else:
            family = constructor.__module__.split(".")[0]
            if (
                family not in _BOOSTERS
                or _constructors((family,))[family] is not constructor
            ):
                raise ValueError("Unsupported booster constructor")
        params = estimator.params
    elif type(estimator) in _BUILTINS.values():
        family = next(
            k for k, factory in _BUILTINS.items() if type(estimator) is factory
        )
        options = estimator.get_params(deep=False)
        params = {
            k: options[k] for k in _VARIABLE[family] | _FIXED[family].keys()
        }
        # Keep the canonical field set of older archives for defaults.
        defaults = _BUILTINS[family]().get_params(deep=False)
        for key in _EXTRA[family]:
            if options[key] != defaults[key]:
                params[key] = options[key]
        if _BUILTINS[family](**params).get_params(deep=False) != options or (
            family == "hist_gradient_boosting"
            and options["max_leaf_nodes"] != _tree_tables.HISTOGRAM_LEAVES
        ):
            raise ValueError("Unsupported boosting objective or options")
    else:
        return None
    info = dict(family=family, weighted=weighted, parameters=params)
    restore(info)
    return info
