# SPDX-License-Identifier: SUL-1.0
"""Runs one CPU rank of shared LightGBM regression on a trusted cluster."""

import dataclasses
import importlib
import math
import socket
from typing import Any

import numpy as np

from falak_ml.forecast import _booster_archive
from falak_ml.forecast import _tree_tables

_FIXED = dict(n_jobs=1, deterministic=True, force_col_wise=True, verbosity=-1)
_VARIABLE = (
    "max_depth",
    "num_leaves",
    "min_child_samples",
    "n_estimators",
    "random_state",
    "learning_rate",
)


def settings(estimator: Any) -> tuple[Any, dict]:
    """Rejects incompatible parameters before starting any worker jobs."""
    module = importlib.import_module("lightgbm")
    # pylint: disable-next=unidiomatic-typecheck
    if type(estimator) is not module.LGBMRegressor:
        raise TypeError("Expected an LGBMRegressor")
    options = estimator.get_params()
    defaults = module.LGBMRegressor().get_params()
    if options.pop("objective") not in (None, "regression"):
        raise ValueError("Expected LightGBM objective='regression'")
    params = {key: options.pop(key) for key in _VARIABLE}
    if params["random_state"] is None:
        params["random_state"] = 0
    for key, value in options.items():
        if key in defaults and value == defaults[key]:
            continue
        if key not in _FIXED or value != _FIXED[key]:
            raise ValueError(f"Unsupported LightGBM parameter: {key}")
    params.update(_FIXED)
    template = _booster_archive.restore(
        dict(family="lightgbm", weighted=True, parameters=params)
    )
    if params["random_state"] > 2**31 - 1:
        raise ValueError("Expected random_state to fit a signed int32")
    return template, params


def reserve() -> socket.socket:
    """Reserves an ephemeral TCP port through the endpoint exchange."""
    handle = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    handle.bind(("0.0.0.0", 0))
    return handle


def summary(host, handle, matrix, weights):
    """Returns only endpoint and sums for the shared initial prediction."""
    w = np.asarray(weights, dtype=np.float64)
    return (
        host,
        handle.getsockname()[1],
        float(w.sum()),
        float(np.dot(matrix[:, -1], w)),
    )


def train(params, matrix, weights, peers, rank, timeout):
    """Trains one collective rank and exports a single portable forest."""
    module = importlib.import_module("lightgbm")
    baseline = math.fsum(p[3] for p in peers) / math.fsum(p[2] for p in peers)
    options = dict(params, objective="regression", boost_from_average=False)
    rounds = options.pop("n_estimators")
    options["num_threads"] = options.pop("n_jobs")
    options["seed"] = options.pop("random_state")
    if len(peers) > 1:
        options.update(
            tree_learner="data",
            machines=",".join(f"{p[0]}:{p[1]}" for p in peers),
            num_machines=len(peers),
            local_listen_port=peers[rank][1],
            time_out=math.ceil(timeout / 60),
        )
    data = module.Dataset(
        matrix[:, :-1],
        label=matrix[:, -1].astype(np.float64) - baseline,
        weight=weights,
    )
    booster = module.train(
        options, data, num_boost_round=rounds, keep_training_booster=True
    )
    try:
        if rank:
            return None
        forest = _tree_tables.boosted(booster, baseline)
        # LightGBM can restore a worker-weighted intercept for unsplit trees.
        # The pooled, sample-weighted mean is the exact constant optimum.
        if len(forest.nodes) == 1:
            forest = dataclasses.replace(
                forest, nodes=np.array([[-1.0, 0.0, 0.0]])
            )
        return dataclasses.replace(forest, engine="lightgbm")
    finally:
        if len(peers) > 1:
            booster.free_network()
