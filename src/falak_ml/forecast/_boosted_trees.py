# SPDX-License-Identifier: SUL-1.0
"""Extract multi-output numeric trees from locally fitted CPU boosters."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from falak_ml.forecast._booster_tables import _oblivious, _tree
from falak_ml.forecast._tree_tables import Forest

MAX_BYTES = 64 * 1024 * 1024


def _catboost(model, rows):
    """Unpack interleaved vector leaves in each symmetric tree."""
    with TemporaryDirectory() as root:
        path = Path(root) / "booster.json"
        model.save_model(str(path), format="json")
        if path.stat().st_size > MAX_BYTES:
            raise ValueError("fitted booster exceeds export size limit")
        data = json.loads(path.read_bytes())
    features = {
        item["feature_index"]: item["flat_feature_index"]
        for item in data["features_info"]["float_features"]
    }
    scale, base = data["scale_and_bias"]
    if scale != 1 or len(base) != len(rows):
        raise ValueError("unsupported booster scale or bias")
    for tree in data["oblivious_trees"]:
        for index, nodes in enumerate(rows):
            leaves = tree["leaf_values"][index :: len(rows)]
            _oblivious(nodes, {**tree, "leaf_values": leaves}, features)
    return base


def _vectors(tree):
    """Returns node values by target, or None for a tree with one output."""
    outputs = int(tree["tree_param"]["size_leaf_vector"])
    if outputs < 2:
        return None
    if "leaf_weights" not in tree:
        values = np.asarray(tree["base_weights"], dtype=np.float32)
        return values.reshape(-1, outputs)
    # XGBoost 3.5 stores leaves apart and points to them in right_children.
    leaves = np.asarray(tree["leaf_weights"], dtype=np.float32)
    ends = np.asarray(tree["left_children"]) == -1
    values = np.zeros((len(ends), outputs), dtype=np.float32)
    places = np.asarray(tree["right_children"])[ends]
    values[ends] = leaves.reshape(-1, outputs)[places]
    return values


def _xgboost(model, rows):
    """Extract vector trees or separate trees indexed by quantile."""
    raw = model.get_booster().save_raw(raw_format="json")
    if len(raw) > MAX_BYTES:
        raise ValueError("fitted booster exceeds export size limit")
    data = json.loads(raw)["learner"]
    base = json.loads(data["learner_model_param"]["base_score"])
    booster = data["gradient_booster"]["model"]
    for index, tree in zip(booster["tree_info"], booster["trees"], strict=True):
        cuts = np.asarray(tree["split_conditions"], dtype=np.float32)
        vectors = _vectors(tree)
        for target in (index,) if vectors is None else range(len(rows)):
            _tree(
                rows[target],
                tree["left_children"],
                tree["right_children"],
                tree["split_indices"],
                cuts,
                cuts if vectors is None else vectors[:, target],
            )
    return np.broadcast_to(np.asarray(base, dtype=np.float32), (len(rows),))


def convert(model, engine, outputs, width):
    """Convert the fitted training library object into numeric tables."""
    rows = [[] for _ in range(outputs)]
    base = (_catboost if engine == "catboost" else _xgboost)(model, rows)
    return tuple(
        Forest(
            np.array(nodes, dtype=float), float(offset), width, False, engine
        )
        for nodes, offset in zip(rows, base, strict=True)
    )
