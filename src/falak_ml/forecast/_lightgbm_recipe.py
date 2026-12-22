# SPDX-License-Identifier: SUL-1.0
"""Training options of a user's LightGBM regressor as plain JSON values."""

import importlib
import math
from typing import Any

import numpy as np

NAME = "LGBMRegressor"
_MODULE = "lightgbm.sklearn"

# LightGBM also accepts options that read or write files. An archive can only
# carry its constructor arguments and these numeric training controls.
_EXTRA = frozenset(
    (
        "verbose verbosity deterministic force_col_wise force_row_wise "
        "max_bin min_data_in_bin feature_fraction feature_fraction_bynode "
        "bagging_fraction bagging_freq bagging_seed feature_fraction_seed "
        "data_random_seed extra_seed extra_trees path_smooth max_delta_step "
        "lambda_l1 lambda_l2 min_gain_to_split min_data_in_leaf "
        "min_sum_hessian_in_leaf seed num_threads"
    ).split()
)


def _constructor() -> type:
    try:
        return getattr(importlib.import_module("lightgbm"), NAME)
    except ImportError as error:
        raise ImportError(
            "Install lightgbm to load this predictor's LGBMRegressor"
        ) from error


def _scalar(value: Any) -> bool:
    """Accepts values that JSON returns unchanged."""
    return value is None or (
        isinstance(value, (bool, int, str))
        or isinstance(value, float)
        and math.isfinite(value)
    )


def matches(estimator: Any) -> bool:
    """Recognizes the exact class without importing LightGBM for others."""
    # A subclass could override training or prediction.
    # pylint: disable=unidiomatic-typecheck
    return (
        type(estimator).__module__ == _MODULE
        and type(estimator) is _constructor()
    )


def restore(params: Any) -> Any:
    """Builds an unfitted regressor after checking every option."""
    constructor = _constructor()
    defaults = constructor().get_params(deep=False)
    if not isinstance(params, dict) or defaults.keys() - params.keys():
        raise ValueError(f"Invalid {NAME} options")
    for name, value in params.items():
        if name not in defaults and name not in _EXTRA:
            raise ValueError(f"Predictor cannot save {NAME} option {name}")
        if not _scalar(value):
            raise ValueError(
                f"Predictor cannot save {NAME} option {name}. "
                "Use None, a string, a boolean or a finite number"
            )
    return constructor(**params)


def describe(estimator: Any) -> dict:
    """Returns every option needed to train the same model again."""
    params = {
        name: value.item() if isinstance(value, np.generic) else value
        for name, value in estimator.get_params(deep=False).items()
    }
    restore(params)
    return params
