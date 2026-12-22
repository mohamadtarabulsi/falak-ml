# SPDX-License-Identifier: SUL-1.0
"""Translate fitted numerical boosters to bounded, data-only trees."""

import dataclasses
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from sklearn import dummy

from falak_ml.forecast import _tree_tables
from falak_ml.forecast.search_presets import _Booster

_MAX_JSON = 32 * 1024**2


def _tree(
    rows: list,
    left: Any,
    right: Any,
    feature: Any,
    threshold: Any,
    value: Any,
    *,
    limit: int = 8,
) -> None:
    """Serializes a native node array in preorder regardless of tree builder."""

    def visit(index: int, depth: int) -> None:
        if depth > limit:
            raise ValueError(f"Boosted trees cannot exceed depth {limit}")
        if left[index] < 0:
            rows.append([-1, value[index], 0])
            return
        parent = len(rows)
        rows.append([feature[index], threshold[index], 0])
        visit(left[index], depth + 1)
        rows[parent][2] = len(rows) - parent
        visit(right[index], depth + 1)

    visit(0, 0)


def _gradient(model: Any, rows: list) -> float:
    """Extracts each residual tree and folds in its learning rate."""
    for estimator in model.estimators_[:, 0]:
        tree = estimator.tree_
        _tree(
            rows,
            tree.children_left,
            tree.children_right,
            tree.feature,
            tree.threshold,
            tree.value[:, 0, 0] * model.learning_rate,
        )
    return model.init_.constant_.item()


def _histogram(model: Any, rows: list) -> float:
    """Exports continuous thresholds with already scaled leaf values."""
    # sklearn exposes histogram tree nodes only on the fitted predictors.
    # pylint: disable=protected-access
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        if np.any(nodes["is_categorical"]):
            raise ValueError("Categorical splits are unsupported")
        _tree(
            rows,
            np.where(nodes["is_leaf"], -1, nodes["left"].astype(int)),
            nodes["right"],
            nodes["feature_idx"],
            nodes["num_threshold"],
            nodes["value"],
            limit=_tree_tables.HISTOGRAM_LEAVES - 1,
        )
    return model._baseline_prediction.item()


def _xgboost(model: Any, rows: list) -> float:
    """Preserves float32 thresholds, leaf values and initial prediction."""
    payload = model.get_booster().save_raw(raw_format="json")
    if len(payload) > _MAX_JSON:
        raise ValueError("XGBoost export is too large")
    data = json.loads(payload)["learner"]
    params = data["learner_model_param"]
    booster = data["gradient_booster"]
    if (
        data["objective"]["name"] != "reg:squarederror"
        or booster["name"] != "gbtree"
        or params.get("num_target", "1") != "1"
    ):
        raise ValueError("Expected single-output XGBoost squared-error trees")
    for tree in booster["model"]["trees"]:
        if any(tree["split_type"]):
            raise ValueError("Categorical splits are unsupported")
        values = np.asarray(tree["split_conditions"], dtype=np.float32)
        _tree(
            rows,
            tree["left_children"],
            tree["right_children"],
            tree["split_indices"],
            values,
            values,
        )
    return float(np.float32(params["base_score"].strip("[]")))


def _oblivious(rows: list, tree: dict, features: dict) -> None:
    """Rebuilds CatBoost leaves with the first split as the low-order bit."""
    splits = tree["splits"] or []
    if len(splits) > 8 or any(
        item["split_type"] != "FloatFeature" for item in splits
    ):
        raise ValueError("Expected numerical CatBoost trees of depth <= 8")

    def visit(index: int, depth: int) -> None:
        if depth == len(splits):
            rows.append([-1, tree["leaf_values"][index], 0])
            return
        split = splits[depth]
        feature = features[split["float_feature_index"]]
        parent = len(rows)
        rows.append([feature, np.float32(split["border"]), 0])
        visit(index, depth + 1)
        rows[parent][2] = len(rows) - parent
        visit(index | (1 << depth), depth + 1)

    visit(0, 0)


def _catboost(model: Any, rows: list) -> float:
    """Reads native JSON only during export from a fitted in-memory model."""
    if model.get_param("loss_function") not in (None, "RMSE"):
        raise ValueError("Expected CatBoost RMSE regression")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.json"
        model.save_model(str(path), format="json")
        if path.stat().st_size > _MAX_JSON:
            raise ValueError("CatBoost export is too large")
        data = json.loads(path.read_bytes())
    scale, bias = data["scale_and_bias"]
    if scale != 1 or len(bias) != 1:
        raise ValueError("Expected unscaled single-output CatBoost trees")
    features = {
        item["feature_index"]: item["flat_feature_index"]
        for item in data["features_info"]["float_features"]
    }
    for tree in data["oblivious_trees"]:
        _oblivious(rows, tree, features)
    return bias[0]


_EXPORTERS = {
    "gradient_boosting": _gradient,
    "hist_gradient_boosting": _histogram,
    "xgboost": _xgboost,
    "catboost": _catboost,
}


def convert(estimator: Any, family: str) -> _tree_tables.Forest:
    """Extracts fitted states without serializing native objects or code."""
    if isinstance(estimator, _tree_tables.Forest):
        if estimator.engine != family:
            raise ValueError("Mismatched boosted tree family")
        return estimator
    model = estimator.model_ if isinstance(estimator, _Booster) else estimator
    if isinstance(model, dummy.DummyRegressor):
        # A constant training target or design bypasses native fitting.
        rows = [[-1, 0, 0]]
        intercept = model.constant_.item()
    elif family == "lightgbm":
        forest = _tree_tables.boosted(model.booster_)
        return dataclasses.replace(forest, engine=family)
    else:
        rows = []
        intercept = _EXPORTERS[family](model, rows)
    return _tree_tables.Forest(
        np.asarray(rows, dtype=float),
        intercept,
        model.n_features_in_,
        False,
        family,
    )
