# SPDX-License-Identifier: SUL-1.0
"""Checks engine parameters that a user adds to the settings of a booster."""

from collections import abc
from typing import Any

import numpy as np

_REFUSED = {
    name: advice
    for advice, names in {
        "Use the argument rounds": (
            "iterations max_iter n_estimators n_iter nrounds num_boost_round "
            "num_iteration num_iterations num_round num_rounds num_tree "
            "num_trees"
        ),
        "Use the argument patience": (
            "early_stopping early_stopping_round early_stopping_rounds "
            "n_iter_no_change od_pval od_type od_wait use_best_model"
        ),
        "Use the argument seed": "random_seed random_state seed",
        "Functions that train on GPUs have the arguments device and devices": (
            "device device_type devices gpu_id num_gpu task_type"
        ),
        # Scores, saved models and encoded labels depend on these.
        "Falak ML sets it": (
            "app application cat_column cat_feature cat_features "
            "categorical_column categorical_feature categorical_features "
            "custom_loss custom_metric enable_categorical eval_metric "
            "feature_types loss loss_function metric metric_types metrics "
            "missing n_jobs nthread nthreads num_thread num_threads objective "
            "objective_type thread_count"
        ),
    }.items()
    for name in names.split()
}
# Other names of the parameters that have a default here. Each engine refuses
# or ignores a second name for the same parameter.
_NAMES = {
    "lightgbm": {
        "eta": "learning_rate",
        "shrinkage_rate": "learning_rate",
        "max_leaf": "num_leaves",
        "max_leaf_nodes": "num_leaves",
        "max_leaves": "num_leaves",
        "num_leaf": "num_leaves",
        "min_child_samples": "min_data_in_leaf",
        "min_data": "min_data_in_leaf",
        "min_data_per_leaf": "min_data_in_leaf",
        "min_samples_leaf": "min_data_in_leaf",
        "verbose": "verbosity",
    },
    "xgboost": {"eta": "learning_rate"},
    "catboost": {"eta": "learning_rate", "max_depth": "depth"},
}


def checked(engine: str, params: Any) -> dict[str, Any]:
    """Returns the parameters under the names that Falak uses for defaults."""
    if params is None:
        return {}
    if not isinstance(params, abc.Mapping) or not all(
        isinstance(name, str) for name in params
    ):
        raise TypeError("params must map names of engine parameters to values")
    refused = sorted(_REFUSED.keys() & params.keys())
    if refused:
        name = refused[0]
        raise ValueError(f"params can't set {name!r}. {_REFUSED[name]}")
    names = _NAMES[engine]
    # Files with plain numbers and text can't hold NumPy numbers.
    result = {
        names.get(name, name): (
            value.item() if isinstance(value, np.generic) else value
        )
        for name, value in params.items()
    }
    if len(result) != len(params):
        raise ValueError("params sets the same parameter under two names")
    if result.get("force_row_wise"):
        # LightGBM refuses this together with the default of Falak ML.
        result.setdefault("force_col_wise", False)
    return result


def spelled(library: Any, params: abc.Mapping[str, Any]) -> None:
    """Refuses names that LightGBM would leave out without a message.

    LightGBM keeps the list of its names in a private class. A release that
    moves it trains as usual, but without this check.
    """
    source = getattr(library.basic, "_ConfigAliases", None)
    names = getattr(source, "_get_all_param_aliases", dict)()
    unknown = set(params).difference(names, *names.values())
    if names and unknown:
        raise ValueError(f"LightGBM has no parameter {min(unknown)!r}")
