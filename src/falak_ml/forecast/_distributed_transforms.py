# SPDX-License-Identifier: SUL-1.0
"""Applies fixed target recipes on workers and joins bounded inverse state."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _transformed_feedback as feedback
from falak_ml.forecast import _transformed_regression as transformed
from falak_ml.forecast import _tree_tables
from falak_ml.forecast import persistence, transforms
from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.pooled import _Pooled

# Share the local forecast implementation and its checkpoint representation.
# pylint: disable=protected-access
Local = FittedRegression | transformed.TransformedRegression


def inner(local: Local) -> FittedRegression:
    """Finds the numeric feature state behind a level forecast."""
    if isinstance(local, transformed.TransformedRegression):
        return local._inner
    return local


def replace(local: Local, **changes) -> Local:
    """Copies recursion state without sharing the inner estimator slot."""
    base = dataclasses.replace(inner(local), **changes)
    if isinstance(local, transformed.TransformedRegression):
        return dataclasses.replace(local, _inner=base)
    return base


def supported(local: Local) -> bool:
    """Restricts distributed checkpoints to reproducible fixed recipes."""
    if isinstance(local, FittedRegression):
        return True
    if not isinstance(local, transformed.TransformedRegression):
        return False
    recipe = local._recipe
    return (
        recipe.lags is not None
        and (bool(recipe.lags) or recipe.log1p)
        and not recipe.scale
        and not recipe.boxcox
        and not recipe.stages
        and local._transformer is None
    )


@dataclasses.dataclass(frozen=True)
class Anchors:
    """Keeps one inversion state and latest original target per series."""

    states: dict[str, transforms._State]
    last: dict[str, float]


def capture(local: Local) -> Anchors | None:
    """Extracts only the per-series data needed to continue a recipe."""
    if isinstance(local, transformed.TransformedRegression):
        return Anchors(local._states, local._last)
    return None


def combine(parts: list[Anchors | None]) -> Anchors | None:
    """Merges disjoint worker states in series order."""
    if all(part is None for part in parts):
        return None
    states = {}
    last = {}
    for part in parts:
        if part is None or not states.keys().isdisjoint(part.states):
            raise ValueError("Expected one transform state per series")
        states.update(part.states)
        last.update(part.last)
    return Anchors(states, last)


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Describes a worker's target transform without its Dask client."""

    lags: tuple[int, ...]
    log1p: bool
    anchors: Anchors | None = None

    def subset(self, ids: abc.Iterable[str]) -> "Recipe":
        """Sends each worker the saved anchors of its own IDs only."""
        if self.anchors is None:
            return self
        states = {key: self.anchors.states[key] for key in ids}
        last = {key: self.anchors.last[key] for key in states}
        return dataclasses.replace(self, anchors=Anchors(states, last))

    def apply(
        self, frame: pd.DataFrame, model: abc.Callable
    ) -> tuple[pd.DataFrame, Anchors | None]:
        """Trims fresh histories or consumes all incremental rows."""
        if not self.lags and not self.log1p:
            return frame, None
        with np.errstate(over="ignore", invalid="ignore"):
            if self.anchors is None:
                recipe = transforms.transform(
                    model, log1p=self.log1p, differences=self.lags
                )
                rows, applied = transformed.prepare(frame, recipe, (1,))
                last = (
                    applied.targets.groupby(level="unique_id").last().to_dict()
                )
                anchors = Anchors(applied.states, last)
            else:
                rows, anchors = self._arrivals(frame)
        if not np.isfinite(rows["y"]).all():
            raise ValueError("Expected finite transformed targets")
        return rows, anchors

    def _arrivals(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, Anchors]:
        """Carries each differencing boundary across adjacent batches."""
        groups = frame.groupby("unique_id", sort=False)
        values = np.empty(len(frame))
        targets = frame["y"].to_numpy(dtype=float)
        states = {}
        last = {}
        for key, positions in groups.indices.items():
            state = self.anchors.states[key]
            observed = targets[positions]
            levels = feedback.levels(state, observed, None)
            states[key], values[positions] = feedback.advance(state, levels)
            last[key] = observed[-1]
        return frame.assign(y=values), Anchors(states, last)


def configure(
    config: _Pooled, previous: Local | None = None, *, refresh: bool = False
) -> Recipe:
    """Rejects target changes when extending a fitted ensemble."""
    current = Recipe(config.differences, config.log1p)
    if previous is not None:
        if isinstance(previous, transformed.TransformedRegression):
            prior = Recipe(previous._recipe.lags, previous._recipe.log1p)
        else:
            prior = Recipe((), False)
        if prior != current:
            raise ValueError(
                "Expected the same target transform as the checkpoint"
            )
        if refresh:
            return dataclasses.replace(current, anchors=capture(previous))
    return current


def wrap(
    base: FittedRegression,
    anchors: Anchors | None,
    selected: tuple[int, ...] = (),
) -> Local:
    """Uses the local implementation for inversion, callbacks and updates."""
    if anchors is None:
        return base
    if set(base._ids) != set(anchors.states):
        raise ValueError("Incomplete target transform state")
    first = anchors.states[base._ids[0]]
    recipe = transforms.transform(
        base._model,
        differences=tuple(map(len, first.anchors)),
        log1p=first.log1p,
    )
    return transformed.TransformedRegression(
        base, anchors.states, None, anchors.last, recipe, selected
    )


def saved_horizon(local: Local) -> int | tuple[int, ...]:
    """Recovers the requested output grid, excluding intermediate levels."""
    base = inner(local)
    if base._model.strategy == "recursive":
        return base._leads[-1]
    return getattr(local, "_selected", ()) or tuple(base._leads)


def grid(local: Local, horizon: int | None) -> tuple:
    """Bounds the dense inversion grid by the last requested output."""
    if isinstance(local, transformed.TransformedRegression):
        horizon = local._limit(horizon)
    return inner(local)._grid(horizon)


def valid_scale(local: FittedRegression) -> bool:
    """Checks that the stored feature state agrees with the last observation."""
    state = local._context
    if not local._model.scale and (
        np.any(state.center != 0) or np.any(state.scale != 1)
    ):
        return False
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        last = (local._reference[:, None] - state.center) / state.scale
    return np.array_equal(state.tail[:, -1:], last)


def restrict(local: Local, rows: pd.DataFrame) -> pd.DataFrame:
    """Omits internal leads after restoring original levels."""
    if isinstance(local, transformed.TransformedRegression):
        return local._restrict(rows)
    return rows


def output_size(local: Local, periods: int) -> int:
    """Counts sparse outputs even when the future input must be dense."""
    if isinstance(local, transformed.TransformedRegression) and local._selected:
        return sum(lead <= periods for lead in local._selected)
    return periods


def validate_checkpoint(fitted: Local) -> None:
    """Limits distributed continuation to supported schemas and trees."""
    local = inner(fitted)
    if not supported(fitted):
        raise ValueError("Expected a recursive boosting or direct checkpoint")
    schema = local._schema
    if (
        any(
            not isinstance(tree, _tree_tables.Forest) or tree.average
            for tree in local._estimators
        )
        or local._model.strategy not in ("recursive", "direct")
        or schema.past
        or schema.vocabulary
        or schema.known_by_horizon
        or not valid_scale(local)
    ):
        raise ValueError("Expected a recursive boosting or direct checkpoint")


def boundary(local: Local) -> pd.Series:
    """Returns the last original observation for each series."""
    base = inner(local)
    anchors = capture(local)
    observations = base._reference if anchors is None else anchors.last
    return pd.Series(observations, index=base._ids, name=base.origin)


class Affine(persistence._Linear):
    """Labels a numeric table whose original solver need not be known."""


def model_name(estimator: object) -> str:
    """Labels the model used by numeric worker predictions."""
    if isinstance(estimator, _tree_tables.Forest):
        return estimator.engine or (
            "forest" if estimator.average else "lightgbm"
        )
    return "linear" if isinstance(estimator, Affine) else "ridge"
