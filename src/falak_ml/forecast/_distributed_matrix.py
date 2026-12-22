# SPDX-License-Identifier: SUL-1.0
"""Fits compatible boosters to one release-filtered Dask matrix."""

import dataclasses
from typing import Any

import numpy as np

from falak_ml.forecast import _distributed_transforms as recipes
from falak_ml.forecast import _distributed_xgboost as xgb
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _tree_tables as trees
from falak_ml.forecast.pooled import _center, _fit, _model


def _coalesce(parts: list, arrays: Any) -> list:
    """Avoids sending LightGBM workers a single training example."""
    shared = [part for part in parts if len(part) == 1]
    if not shared:
        return parts
    large = [part for part in parts if len(part) > 1]
    if len(shared) == 1:
        shared.append(large.pop())
    large.append(arrays.concatenate(shared, axis=0).rechunk({0: -1}))
    return large


def check(params: dict) -> None:
    """Requires ordinary, identity-link squared-error checkpoint fits."""
    if isinstance(params, xgb.Parameters):
        return
    aliases = (
        "objective_type",
        "application",
        "app",
        "loss",
        "boosting",
        "boost",
        "regression_sqrt",
        "poisson_max_delta_step",
        "linear_trees",
    )
    if (
        params.get("objective")
        not in (
            None,
            "regression",
            "regression_l2",
            "l2",
            "mse",
            "mean_squared_error",
        )
        or params.get("boosting_type", "gbdt") not in ("gbdt", "rf")
        or params.get("reg_sqrt", False)
        or params.get("linear_tree", False)
        or params.get("zero_as_missing", False)
        or any(key in params for key in aliases)
    ):
        raise ValueError(
            "Expected squared-error GBDT or RF and ordinary numerical splits"
        )

    if params.get("boosting_type") == "rf":
        fraction = params.get("bagging_fraction", params.get("subsample", 1))
        frequency = params.get("bagging_freq", params.get("subsample_freq", 0))
        columns = params.get(
            "feature_fraction", params.get("colsample_bytree", 1)
        )
        if not ((frequency > 0 and 0 < fraction < 1) or 0 < columns < 1):
            raise ValueError(
                "LightGBM RF requires row or feature sampling. Try "
                "subsample=0.8 and subsample_freq=1."
            )


def _averaged(booster: Any, intercept: float) -> trees.Forest:
    """Folds each LightGBM forest's own averaging factor into its leaves."""
    model = booster.dump_model()
    if (
        model["objective"] != "regression"
        or not model["average_output"]
        or not model["tree_info"]
    ):
        raise ValueError("Expected an averaging LightGBM regression forest")
    rows = []
    for item in model["tree_info"]:
        # pylint: disable-next=protected-access
        trees._tree(rows, item["tree_structure"])
    nodes = np.asarray(rows, dtype=float)
    # Preserve double precision LightGBM splits. A later residual forest can
    # have a different tree count and must not rescale these trees.
    nodes[nodes[:, 0] == -1, 1] /= len(model["tree_info"])
    return trees.Forest(nodes, intercept, model["max_feature_idx"] + 1, False)


@dataclasses.dataclass(frozen=True)
class Matrix:
    """Stores Dask arrays backed by prepared rows and bounded lag state."""

    parts: list
    count: int
    width: int
    mean: float
    weighted: bool
    context: design.Context
    reference: np.ndarray
    anchors: recipes.Anchors | None
    counts: tuple[int, ...]

    def fit(
        self,
        client: Any,
        arrays: Any,
        lightgbm: Any,
        params: dict,
        prior: trees.Forest | None = None,
    ) -> trees.Forest:
        """Fits a new booster without reconstructing the feature graph."""
        baseline = _center(params, np.asarray([self.mean]))
        is_xgboost = isinstance(params, xgb.Parameters)
        if is_xgboost and prior is not None:
            params = xgb.Parameters(params, base_score=0.0)
        if self.count == 1 and baseline is None and not is_xgboost:
            raise ValueError("Need two examples with boost_from_average=False")
        model = _model(params, client, lightgbm)
        booster = None
        if self.count > 1 or is_xgboost:
            with client.as_current():
                booster = _fit(
                    model,
                    arrays,
                    self.parts if is_xgboost else _coalesce(self.parts, arrays),
                    baseline,
                    weighted=self.weighted,
                )
        if booster is None:
            width = self.width - 1 - int(self.weighted)
            forest = trees.Forest(
                np.array([[-1.0, 0.0, 0.0]]), baseline, width, False
            )
        elif isinstance(booster, trees.Forest):
            forest = booster
        elif params.get("boosting_type") == "rf":
            forest = _averaged(booster, baseline or 0.0)
        else:
            forest = trees.boosted(booster, baseline or 0.0)
        return xgb.append(prior, forest)
