# SPDX-License-Identifier: SUL-1.0
"""Portable, numeric tree ensembles for one-dimensional regression."""

import dataclasses
from typing import Any

import numpy as np
from sklearn import ensemble

# The catalog uses this leaf cap even when maximum depth is unspecified.
HISTOGRAM_LEAVES = 31

# LightGBM objectives that return the sum of the leaves without a link.
_IDENTITY = frozenset(
    "regression regression_l1 huber fair quantile mape".split()
)


def _roots(nodes: np.ndarray, width: int) -> np.ndarray:
    """Validates forward-only edges and returns the roots in boosting order.

    Internal rows hold a column, threshold and relative right-child offset.
    Left children immediately follow their parents. A leaf stores -1, the
    output and zero. Each non-root must be reached by exactly one edge.
    """
    if len(nodes) == 0 or not np.isfinite(nodes).all():
        raise ValueError("Expected finite, nonempty tree tables")
    feature, _, offset = nodes.T
    branch = np.flatnonzero(feature != -1)
    if (
        (feature < -1).any()
        or (feature >= width).any()
        or (feature != np.floor(feature)).any()
        or (offset[feature == -1] != 0).any()
        or (offset[branch] < 2).any()
        or (offset != np.floor(offset)).any()
        or (offset[branch] >= len(nodes) - branch).any()
    ):
        raise ValueError("Invalid tree feature or child offset")
    children = np.concatenate((branch + 1, branch + offset[branch].astype(int)))
    parents = np.bincount(children, minlength=len(nodes))
    if (parents > 1).any():
        raise ValueError("Tree node has multiple parents")
    return np.flatnonzero(parents == 0)


@dataclasses.dataclass(frozen=True)
class Forest:
    """Evaluates a validated sum or average of numerical regression trees."""

    nodes: np.ndarray
    intercept: float
    width: int
    average: bool
    engine: str = ""
    roots: np.ndarray = dataclasses.field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "roots", _roots(self.nodes, self.width))
        if self.engine:
            self._check_bounds()
        self.nodes.setflags(write=False)

    def _check_bounds(self) -> None:
        """Caps traversal work for a single archived boosting stage."""
        if len(self.roots) > 256:
            raise ValueError("Expected at most 256 boosted trees")
        if self.engine == "hist_gradient_boosting":
            self._check_leaves()
            return
        level = self.roots
        for _ in range(8):
            parents = level[self.nodes[level, 0] >= 0]
            offsets = self.nodes[parents, 2].astype(int)
            level = np.concatenate((parents + 1, parents + offsets))
        if np.any(self.nodes[level, 0] >= 0):
            raise ValueError("Boosted trees cannot exceed depth 8")

    def _check_leaves(self) -> None:
        """Counts splits by root, allowing up to 30 on a single branch."""
        level = self.roots
        owners = np.arange(len(level))
        leaves = np.ones(len(level), dtype=int)
        while len(level):
            # Each split replaces a leaf with two leaves in the same tree.
            split = self.nodes[level, 0] >= 0
            owners = owners[split]
            leaves += np.bincount(owners, minlength=len(leaves))
            if (leaves > HISTOGRAM_LEAVES).any():
                raise ValueError("Histogram trees cannot exceed 31 leaves")
            parents = level[split]
            offsets = self.nodes[parents, 2].astype(int)
            level = np.concatenate((parents + 1, parents + offsets))
            owners = np.tile(owners, 2)

    def _leaves(self, part: np.ndarray) -> np.ndarray:
        """Finds the leaf of every row and tree, following open paths only."""
        feature, threshold, right = self.nodes.T
        feature, right = feature.astype(int), right.astype(int)
        compare = np.less if self.engine == "xgboost" else np.less_equal
        values = part.ravel()
        nodes = np.tile(self.roots, len(part))
        rows = np.arange(len(part)) * self.width
        rows = np.repeat(rows, len(self.roots))
        leaves = nodes.copy()
        paths = np.arange(len(nodes))
        while True:
            columns = feature[nodes]
            inner = np.flatnonzero(columns >= 0)
            if not inner.size:
                return leaves.reshape(len(part), -1)
            paths, rows = paths[inner], rows[inner]
            nodes, columns = nodes[inner], columns[inner]
            test = compare(values[rows + columns], threshold[nodes])
            nodes = nodes + np.where(test, 1, right[nodes])
            leaves[paths] = nodes

    def predict(self, design: np.ndarray) -> np.ndarray:
        """Traverses trees in bounded batches without loading native models."""
        if design.shape[1] != self.width or not np.isfinite(design).all():
            raise ValueError("Expected a finite matrix matching tree features")
        if self.average or self.engine in (
            "xgboost",
            "catboost",
            "gradient_boosting",
        ):
            # These engines quantize inputs before making split decisions.
            with np.errstate(over="ignore"):
                design = design.astype(np.float32).astype(float)
            if not np.isfinite(design).all():
                raise ValueError("Forest input exceeds float32 range")
        initial = self.engine in (
            "xgboost",
            "gradient_boosting",
            "hist_gradient_boosting",
        )
        values = np.empty(len(design))
        size = max(1, 262144 // len(self.roots))
        for start in range(0, len(values), size):
            part = design[start : start + size]
            scores = self.nodes[self._leaves(part), 1]
            if initial:
                scores = np.column_stack(
                    (np.full(len(part), self.intercept), scores)
                )
                if self.engine == "xgboost" and len(self.nodes) > 1:
                    scores = scores.astype(np.float32)
            # A pairwise reduction could change the branches of a later lead.
            values[start : start + size] = np.cumsum(scores, axis=1)[:, -1]
        if self.average:
            values /= len(self.roots)
        return values if initial else values + self.intercept

    def extend(self, other: "Forest") -> "Forest":
        """Appends a residual fit without changing any earlier tree."""
        return Forest(
            np.concatenate((self.nodes, other.nodes)),
            self.intercept + other.intercept,
            self.width,
            False,
        )


def _sklearn(model: Any) -> Forest:
    """Exports the threshold rules and unscaled leaf means of a forest."""
    blocks = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        indices = np.arange(tree.node_count)
        order = indices
        if model.max_leaf_nodes is not None:
            # Limiting leaves changes the tree builder to best-first.
            traversal = []
            stack = [0]
            while stack:
                index = stack.pop()
                traversal.append(index)
                if tree.children_left[index] != -1:
                    stack.extend(
                        (tree.children_right[index], tree.children_left[index])
                    )
            order = np.asarray(traversal)
        branch = tree.children_left[order] != -1
        right = np.argsort(order)[tree.children_right[order]]
        blocks.append(
            np.column_stack(
                (
                    np.where(branch, tree.feature[order], -1),
                    np.where(
                        branch, tree.threshold[order], tree.value[order, 0, 0]
                    ),
                    np.where(branch, right - indices, 0),
                )
            )
        )
    return Forest(np.concatenate(blocks), 0.0, model.n_features_in_, True)


def _tree(rows: list, tree: dict) -> None:
    """Flattens a LightGBM tree in depth-first order."""
    stack = [(tree, None)]
    while stack:
        node, parent = stack.pop()
        if parent is not None:
            rows[parent][2] = len(rows) - parent
        if "leaf_value" in node:
            if "leaf_coeff" in node:
                raise ValueError("Linear leaves are unsupported")
            rows.append([-1, node["leaf_value"], 0])
        else:
            if node["decision_type"] != "<=" or node["missing_type"] == "Zero":
                raise ValueError("Expected ordinary numerical splits")
            stack.append((node["right_child"], len(rows)))
            stack.append((node["left_child"], None))
            threshold = node["threshold"]
            # Dense LightGBM input treats both tiny boundary values as zero.
            zero = float(np.float32(1e-35))
            if -zero <= threshold < 0:
                threshold = np.nextafter(-zero, -np.inf)
            elif 0 <= threshold < zero:
                threshold = zero
            rows.append([node["split_feature"], threshold, 0])


def boosted(
    booster: Any,
    intercept: float = 0.0,
    objectives: frozenset[str] = frozenset(("regression",)),
) -> Forest:
    """Extracts trees whose leaf values add up to the prediction."""
    model = booster.dump_model()
    if model["objective"] not in objectives or model["average_output"]:
        name, expected = model["objective"], ", ".join(sorted(objectives))
        raise ValueError(
            f"Cannot export LightGBM objective {name}. "
            f"Expected additive trees with {expected}"
        )
    rows = []
    for item in model["tree_info"]:
        _tree(rows, item["tree_structure"])
    return Forest(
        np.asarray(rows, dtype=float),
        intercept,
        model["max_feature_idx"] + 1,
        False,
    )


def convert(estimator: Any) -> Forest | None:
    """Accepts exact estimator types with known prediction semantics."""
    if isinstance(estimator, Forest):
        return estimator
    if type(estimator) in (
        ensemble.RandomForestRegressor,
        ensemble.ExtraTreesRegressor,
    ):
        return _sklearn(estimator)
    if type(estimator).__module__ == "lightgbm.sklearn":
        # LightGBM is only needed while exporting the native estimator.
        import lightgbm  # pylint: disable=import-outside-toplevel

        # A subclass could override prediction and change the output.
        # pylint: disable=unidiomatic-typecheck
        if type(estimator) is lightgbm.LGBMRegressor:
            return boosted(estimator.booster_, objectives=_IDENTITY)
    return None
