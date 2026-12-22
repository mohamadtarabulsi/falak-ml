# SPDX-License-Identifier: SUL-1.0
"""Forecasts quantiles and paths from regression forests' leaf distributions."""

from collections import abc
import dataclasses
import fractions
from typing import Any, TypeAlias

import numpy as np
import pandas as pd
from sklearn import ensemble

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _distributions
from falak_ml.forecast import _pooled
from falak_ml.forecast import _validation
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.regression import regression

_Regressor: TypeAlias = (
    ensemble.RandomForestRegressor | ensemble.ExtraTreesRegressor
)


@dataclasses.dataclass(frozen=True)
class _Leaves:
    """Stores all eligible labels once per tree, grouped by terminal node."""

    labels: np.ndarray
    start: np.ndarray
    end: np.ndarray
    weights: np.ndarray | None

    @classmethod
    def build(cls, tree: Any, batch: _pooled.Batch) -> "_Leaves":
        """Routes the full training set, including out-of-bag observations."""
        nodes = tree.apply(batch.design)
        counts = np.bincount(nodes, minlength=tree.tree_.node_count)
        end = counts.cumsum()
        order = np.argsort(nodes, kind="stable")
        return cls(
            batch.targets[order],
            end - counts,
            end,
            None if batch.weights is None else batch.weights[order],
        )

    def draw(self, nodes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draws a target in proportion to its mass within the reached leaf."""
        if self.weights is None:
            return self.labels[rng.integers(self.start[nodes], self.end[nodes])]
        result = np.empty(len(nodes))
        uniforms = rng.random(len(nodes))
        for node in np.unique(nodes):
            rows = nodes == node
            span = slice(self.start[node], self.end[node])
            cdf = self.weights[span].cumsum(dtype=np.longdouble)
            index = np.searchsorted(cdf / cdf[-1], uniforms[rows], side="right")
            result[rows] = self.labels[span][index]
        return result


def _mass(block, threshold, weights):
    """Returns the exact share at or below the proposed quantile."""
    selected = block <= threshold
    if weights is None:
        return fractions.Fraction(np.count_nonzero(selected), len(block))
    total = sum(map(fractions.Fraction, weights))
    return sum(map(fractions.Fraction, weights[selected])) / total


def _inverse(
    blocks: list[np.ndarray],
    levels: np.ndarray,
    weights: list[np.ndarray] | None,
) -> np.ndarray:
    """Inverts the CDF of an equal mixture of empirical distributions."""
    lengths = np.array([len(block) for block in blocks])
    labels = np.concatenate(blocks)
    if weights is None:
        masses = np.repeat(1 / lengths.astype(np.longdouble), lengths)
    else:
        # Normalize within each leaf so a large leaf cannot dominate the trees.
        masses = np.concatenate(
            [
                w.astype(np.longdouble) / w.sum(dtype=np.longdouble)
                for w in weights
            ]
        )
    order = np.argsort(labels)
    cdf = masses[order].cumsum() / len(blocks)
    # At an exact jump, summing many small masses can advance the quantile
    # to the next distinct observation. Resolve only ambiguous jumps exactly.
    tolerance = (
        np.finfo(cdf.dtype).eps * (len(labels) + 2) + np.finfo(float).eps
    )
    lower = np.searchsorted(cdf, levels - tolerance)
    upper = np.searchsorted(cdf, levels + tolerance).clip(max=len(order) - 1)
    for index in np.flatnonzero(lower < upper):
        while lower[index] < upper[index]:
            middle = (lower[index] + upper[index]) // 2
            threshold = labels[order[middle]]
            cumulative = sum(
                _mass(block, threshold, None if weights is None else weights[i])
                for i, block in enumerate(blocks)
            )
            if float(cumulative / len(blocks)) < levels[index]:
                lower[index] = middle + 1
            else:
                upper[index] = middle
    return labels[order[lower]]


@dataclasses.dataclass(frozen=True)
class _Forest:
    """Looks up observed targets in the leaves reached by a query."""

    model: _Regressor
    leaves: list[_Leaves]

    def quantiles(self, design: np.ndarray, levels: np.ndarray) -> np.ndarray:
        """Computes empirical quantiles for each forecast vector."""
        result = np.empty((len(design), len(levels)))
        for index, nodes in enumerate(self.model.apply(design)):
            blocks = []
            weights = []
            for leaf, node in zip(self.leaves, nodes, strict=True):
                span = slice(leaf.start[node], leaf.end[node])
                blocks.append(leaf.labels[span])
                if leaf.weights is not None:
                    weights.append(leaf.weights[span])
            result[index] = _inverse(blocks, levels, weights or None)
        return result

    def draw(self, design: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Samples one tree uniformly then draws a target from its leaf."""
        count = len(self.leaves)
        trees = rng.integers(count, size=len(design))
        ends = np.bincount(trees, minlength=count).cumsum()
        groups = np.split(np.argsort(trees, kind="stable"), ends[:-1])
        result = np.empty(len(design))
        for tree, leaf, rows in zip(
            self.model.estimators_, self.leaves, groups, strict=True
        ):
            if rows.size:
                nodes = tree.apply(design[rows])
                result[rows] = leaf.draw(nodes, rng)
        return result


def _fit(
    model: _Regression, groups: list[_pooled.Training], leads: abc.Sequence[int]
) -> _Forest:
    """Fits tree splits and indexes the same release-eligible labels."""
    batch = _pooled.batch(groups, leads, stacked=model.strategy == "stacked")
    if batch.weights is not None:
        # A bootstrap sample of only zero-weight rows has no distribution.
        positive = batch.weights > 0
        weights = batch.weights[positive]
        batch = _pooled.Batch(
            batch.design[positive],
            batch.targets[positive],
            [],
            None if (weights == weights[0]).all() else weights,
        )
    fitted = batch.fit(model.estimator)
    return _Forest(
        fitted, [_Leaves.build(tree, batch) for tree in fitted.estimators_]
    )


@dataclasses.dataclass(frozen=True)
class _Forecast(ForecasterBase):
    """Applies the selected distribution strategy at each forecast origin."""

    model: _Regression
    levels: np.ndarray
    seed: int = 0

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits on available training pairs and restores input row order."""
        panel = self.model.prepare(history, future, freq)
        return self.predict(panel, future)

    def predict(self, panel, future: pd.DataFrame) -> pd.DataFrame:
        """Evaluates a prepared panel, including predictor-specific inputs."""
        recursive = self.model.strategy == "recursive"
        if recursive:
            predictions = self._simulate(
                panel.groups, panel.last, panel.inputs, panel.tail
            )
        else:
            predictions = self._quantiles(
                panel.groups, panel.last, panel.inputs
            )
        if self.model.scale:
            with np.errstate(over="ignore", invalid="ignore"):
                predictions = (
                    predictions * panel.scale[:, :, None]
                    + panel.center[:, :, None]
                )
        if not np.isfinite(predictions).all():
            raise ValueError("Rescaled predictions must be finite.")

        rows = _distributions.expand(
            future[["unique_id", "ds"]],
            "sample" if recursive else "quantile",
            self.levels,
        )
        order = np.argsort(panel.keys.index.to_numpy())
        rows["prediction"] = predictions.reshape(len(future), -1)[order].ravel()
        return rows

    def _quantiles(
        self,
        groups: list[_pooled.Training],
        last: np.ndarray,
        inputs: np.ndarray,
    ) -> np.ndarray:
        """Uses a shared lead feature or distinct fits at a fixed origin."""
        size, horizon, _ = inputs.shape
        predictions = np.empty((size, horizon, len(self.levels)))
        shared = None
        if self.model.strategy == "stacked":
            shared = _fit(self.model, groups, range(1, horizon + 1))
        for step in range(horizon):
            design = np.column_stack((last, inputs[:, step]))
            if shared is not None:
                forest = shared
                design = np.column_stack((design, np.full(size, step + 1)))
            else:
                forest = _fit(self.model, groups, (step + 1,))
            predictions[:, step] = forest.quantiles(design, self.levels)
        return predictions

    def _simulate(
        self,
        groups: list[_pooled.Training],
        last: np.ndarray,
        inputs: np.ndarray,
        values: np.ndarray,
    ) -> np.ndarray:
        """Updates lag and rolling features with each path's own draws."""
        size, horizon, _ = inputs.shape
        count = len(self.levels)
        spec = self.model.spec
        forest = _fit(self.model, groups, (1,))
        rng = np.random.default_rng(self.seed)
        last = np.repeat(last, count, axis=0)
        tail = np.repeat(values[:, -spec.width :], count, axis=0)
        predictions = np.empty((size, horizon, count))
        for step in range(horizon):
            design = np.column_stack(
                (last, np.repeat(inputs[:, step], count, axis=0))
            )
            draws = forest.draw(design, rng)
            predictions[:, step] = draws.reshape(size, count)
            if step + 1 < horizon:
                tail[:, :-1] = tail[:, 1:]
                tail[:, -1] = draws
                last = spec.advance(tail, last)
        return predictions


def _template(estimator: _Regressor | None) -> _Regressor:
    """Returns a supported unfitted model template."""
    if estimator is None:
        return ensemble.RandomForestRegressor(
            n_estimators=64, min_samples_leaf=4, random_state=0, n_jobs=1
        )
    if not isinstance(estimator, _Regressor):
        raise TypeError("Expected RandomForestRegressor or ExtraTreesRegressor")
    return estimator


def forest_quantiles(
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    *,
    estimator: _Regressor | None = None,
    strategy: str = "direct",
    **options: Any,
) -> _Forecast:
    """Estimates conditional quantiles from all labels sharing terminal leaves.

    Each tree has equal mass. Within its matching leaf the mass is divided
    over all eligible labels, including out-of-bag observations. Labels have
    equal mass unless Predictor supplies target-row sample weights.

    Args:
        quantiles: Distinct probabilities strictly inside (0, 1).
        estimator: RandomForestRegressor or ExtraTreesRegressor template.
            Defaults to a seeded random forest with 64 trees.
        strategy: "direct" fits per lead. "stacked" includes the lead as
            a feature in one shared fit.
        **options: Lag, window, ewm, calendar, scale and transform options
            accepted by regression().

    Returns:
        Callable for probabilistic() with quantile output.
    """
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantiles")
    if strategy not in ("direct", "stacked"):
        raise ValueError("Expected direct or stacked strategy")
    model = regression(_template(estimator), strategy=strategy, **options)
    return _Forecast(model, np.sort(levels))


def forest_samples(
    *,
    estimator: _Regressor | None = None,
    samples: int = 256,
    seed: int = 0,
    **options: Any,
) -> _Forecast:
    """Simulates paths from a one-step quantile regression forest.

    Args:
        estimator: RandomForestRegressor or ExtraTreesRegressor template.
            Set its random_state to reproduce tree splits.
        samples: Number of paths per ID, at least two.
        seed: Nonnegative integer controlling tree and leaf label draws.
        **options: Lag, window, ewm, calendar, scale and transform options
            accepted by regression().

    Returns:
        Callable for probabilistic() with sample output.
    """
    count = _validation.positive(samples, "samples")
    if count < 2:
        raise ValueError("Use at least two samples")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("Expected a nonnegative integer seed")
    model = regression(_template(estimator), strategy="recursive", **options)
    return _Forecast(model, np.arange(count), int(seed))
