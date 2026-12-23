# SPDX-License-Identifier: SUL-1.0
"""Assembles global regression examples in a single dense training matrix."""

from collections import abc
import contextlib
import dataclasses
import functools
from typing import Any

import numpy as np
from sklearn import base, config_context, linear_model
from sklearn import pipeline, preprocessing
from sklearn.utils.validation import has_fit_parameter

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _example_share
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _processors
from falak_ml.forecast import _tree_devices
from falak_ml.forecast import training_budget
from falak_ml.forecast._regression_features import Array as _Array

# Largest range of a steady input, as a share of the target's deviation.
_STEADY = 0.01

# Changes smaller than this share of the deviation are rounding errors.
_ROUNDING = 1e-6


def standardize(values: _Array, step: int = 0) -> tuple[_Array, _Array, _Array]:
    """Calculates finite, per-series target statistics from training only.

    With a step, the scale is the deviation of changes over that many periods.
    A series that changes by the same amount each time keeps its usual scale.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        center = values.mean(axis=1, keepdims=True)
        scale = values.std(axis=1, keepdims=True)
        if step:
            changes = values[:, step:] - values[:, :-step]
            spread = changes.std(axis=1, keepdims=True)
            scale = np.where(spread > _ROUNDING * scale, spread, scale)
        scale[scale == 0] = 1
        targets = (values - center) / scale
    if not np.isfinite(scale).all() or not np.isfinite(targets).all():
        raise ValueError("Expected finite standardized targets and scales")
    return targets, center, scale


def floor(values: _Array, center: _Array, scale: _Array) -> _Array:
    """Finds zero in model units for each series that was never negative."""
    zero = (-center / scale)[:, 0]
    return np.where(values.min(axis=1) < 0, -np.inf, zero)


@dataclasses.dataclass(frozen=True)
class Training:
    """Stores inputs for series of equal length, indexed by ID and time."""

    targets: _Array
    origins: _Array
    known: _Array
    past: _Array | None = None
    static: _Array | None = None
    dates: np.ndarray | None = None
    known_at: np.ndarray | None = None
    releases: np.ndarray | None = None
    cutoffs: np.ndarray | None = None
    masks: dict[int, horizon_features.Mask] = dataclasses.field(
        default_factory=dict
    )

    weights: _Array | None = None
    # Marks the leading columns of origins measured in units of the target.
    same_units: tuple[bool, ...] = ()

    @property
    def availability_dates(self) -> np.ndarray:
        """Returns release cutoffs, including the forecast delay if any."""
        return self.dates if self.cutoffs is None else self.cutoffs

    def features(self, lead: int) -> abc.Iterator[_Array]:
        """Aligns past information and target-date features at a given lead."""
        rows = self.origins.shape[1] - lead
        yield self.origins[:, :rows]
        if self.past is not None:
            yield self.past[:, :rows]
        if self.static is not None:
            size, width = self.static.shape
            yield np.broadcast_to(self.static[:, None, :], (size, rows, width))
        yield self.known[:, -rows:]

    def eligible(self, lead: int) -> tuple[int, np.ndarray | None]:
        """Reconstructs which inputs had been released by each origin."""
        rows = self.origins.shape[1] - lead
        if rows <= 0:
            return 0, None
        mask = self.masks.get(lead)
        check_known = self.known_at is not None and (
            mask is None or mask.needs_release
        )
        if not check_known and self.releases is None:
            return len(self.targets) * rows, None
        indices = np.arange(
            len(self.dates) - rows - lead + 1, len(self.dates) - lead + 1
        )
        origins = self.availability_dates[indices]
        keep = np.ones((len(self.targets), rows), dtype=bool)
        if check_known:
            keep &= self.known_at[:, -rows:] < origins
        if self.releases is not None:
            keep &= self.releases[:, indices - 1] < origins
        count = int(keep.sum())
        return count, None if count == keep.size else keep

    def write(
        self,
        lead: int,
        keep: np.ndarray | None,
        design: _Array,
        labels: _Array,
    ) -> None:
        """Copies eligible features and labels into a slice of the final fit."""
        rows = self.origins.shape[1] - lead
        targets = self.targets[:, -rows:]
        offset = 0
        for feature in self.features(lead):
            width = feature.shape[-1]
            view = design[:, offset : offset + width]
            if keep is None:
                view.reshape(feature.shape)[:] = feature
            else:
                view[:] = feature[keep]
            offset += width
        mask = self.masks.get(lead)
        if mask and mask.excluded:
            start = offset - self.known.shape[-1]
            design[:, start + np.asarray(mask.excluded)] = 0.0
        if keep is None:
            labels.reshape(targets.shape)[:] = targets
        else:
            labels[:] = targets[keep]


def supports_weight(learner: Any) -> bool:
    """Check the final estimator using the same rule as weight routing."""
    while isinstance(learner, pipeline.Pipeline):
        if not learner.steps:
            return False
        learner = learner.steps[-1][1]
    return hasattr(learner, "fit") and has_fit_parameter(
        learner, "sample_weight"
    )


def _spares_inputs(learner: Any) -> bool:
    """Returns whether a library is known to leave its training rows alone."""
    package = type(learner).__module__.partition(".")[0]
    return package in {"lightgbm", "xgboost", "catboost"}


@contextlib.contextmanager
def _overwriting(learner: Any):
    """Lets linear models center arrays in place that nobody reads again.

    Their own copy would take as much memory as the training rows. The
    setting of the caller returns after the fit.
    """
    if type(learner) not in (linear_model.Ridge, linear_model.LinearRegression):
        yield
        return
    setting = learner.copy_X
    learner.copy_X = False
    try:
        yield
    finally:
        learner.copy_X = setting


def _fit_weights(
    learner: Any, weights: _Array, *, required: bool = True
) -> dict[str, _Array]:
    """Routes the same weights to the final estimator and compatible steps."""
    if isinstance(learner, pipeline.Pipeline):
        result = {}
        for index, (name, step) in enumerate(learner.steps):
            last = index == len(learner.steps) - 1
            params = _fit_weights(step, weights, required=required and last)
            result.update({f"{name}__{key}": v for key, v in params.items()})
        return result
    if supports_weight(learner):
        return {"sample_weight": weights}
    if required:
        raise ValueError("The final regressor must accept sample_weight")
    return {}


def _first_step(learner: Any) -> Any:
    """Finds the step that reads the inputs inside pipelines and wrappers."""
    while True:
        if isinstance(learner, pipeline.Pipeline) and learner.steps:
            learner = learner.steps[0][1]
        elif getattr(learner, "estimator", None) is not None:
            learner = learner.estimator
        else:
            return learner


def _level_steady_inputs(learner: Any, rows: "Batch", design: _Array) -> None:
    """Replaces past values that hardly ever move by their average.

    The rolling mean of a series that repeats each week varies by roundoff.
    Divided by its spread it looks like any other input, and a recursive
    forecast multiplies its own tiny errors at every step. The limit follows
    the spread of the target, so inputs in other units don't take part.
    """
    scaler = _first_step(learner)
    if not isinstance(scaler, preprocessing.StandardScaler):
        return
    active = slice(None) if rows.weights is None else rows.weights > 0
    with np.errstate(over="ignore", invalid="ignore"):
        limit = _STEADY * rows.targets[active].std()
    for index in np.flatnonzero(rows.same_units):
        column = design[active, index]
        if 0 < np.ptp(column) < limit:
            design[:, index] = column.mean()


def _constant_inputs(learner: Any, design: _Array, weights: _Array):
    """Finds weighted constants before a pipeline centers and scales them.

    Roundoff in the weighted variance of an exactly constant column can
    produce a tiny negative number. Subtracting that constant before fitting
    makes its variance exactly zero. Restore the fitted mean for inference.
    """
    if not isinstance(learner, pipeline.Pipeline):
        return None
    scaler = learner.steps[0][1]
    if (
        not isinstance(scaler, preprocessing.StandardScaler)
        or not scaler.with_mean
        or not scaler.with_std
    ):
        return None
    active = weights[:, None] > 0
    center = design.min(axis=0, where=active, initial=np.inf)
    upper = design.max(axis=0, where=active, initial=-np.inf)
    fixed = (upper == center) & (center != 0)
    if not fixed.any():
        return None
    design[:, fixed] -= center[fixed]
    return fixed, center[fixed]


def relative(weights: _Array | None) -> _Array | float:
    """Scales weights to a mean of one, which leaves their units out."""
    if weights is None:
        return 1.0
    weights = weights / weights.max()
    return weights / weights.mean()


def learn(
    learner: Any,
    design: _Array,
    targets: _Array,
    weights: _Array | None = None,
    options: abc.Mapping[str, Any] | None = None,
) -> Any:
    """Fits in place, passing weights to every step that accepts them."""
    fit = _tree_devices.fitting(learner)
    if options:
        fit = functools.partial(fit, **options)
    if weights is None:
        with _processors.training(learner, design.size):
            errors.call("fit", fit, design, targets)
        return learner
    # Use explicit pipeline step names regardless of global routing.
    params = _fit_weights(learner, weights)
    constants = _constant_inputs(learner, design, weights)
    with (
        config_context(enable_metadata_routing=False),
        _processors.training(learner, design.size),
    ):
        errors.call("fit", fit, design, targets, **params)
    if constants is not None:
        fixed, centers = constants
        learner.steps[0][1].mean_[fixed] = centers
    return learner


@dataclasses.dataclass(frozen=True)
class Batch:
    """Stores the design for one estimator and its source row selections."""

    design: _Array
    targets: _Array
    segments: list[tuple[int, int, np.ndarray | None, slice]]
    weights: _Array | None = None
    same_units: tuple[bool, ...] = ()

    def fit(
        self,
        estimator: Any,
        *,
        preserve: bool = False,
        fit_kwargs: abc.Mapping[str, Any] | None = None,
    ) -> Any:
        """Fits a fresh estimator, optionally preserving inputs."""
        learner = errors.call("fit", base.clone, estimator)
        arrays = (self.design, self.targets, self.weights)
        # Some estimators center inputs in place if copy_X=False.
        if preserve and not _spares_inputs(learner):
            arrays = [
                None if item is None else item.copy(order="K")
                for item in arrays
            ]
        _level_steady_inputs(learner, self, arrays[0])
        # The arrays are copies, or the caller has no use for them anymore.
        with _overwriting(learner):
            return learn(learner, *arrays, fit_kwargs)

    def weighted(self) -> tuple[_Array, _Array, _Array | None]:
        """Returns only the examples that count, with any weights they have."""
        if self.weights is None:
            return self.design, self.targets, None
        keep = self.weights > 0
        return self.design[keep], self.targets[keep], self.weights[keep]


def batch(
    groups: abc.Sequence[Training],
    leads: abc.Sequence[int],
    *,
    stacked: bool = False,
    budget: training_budget.TrainingBudget | None = None,
) -> Batch:
    """Collects one estimator's examples across histories and selected leads.

    Count eligible rows before allocating. This avoids concatenating a full
    matrix per group and lead, especially with unequal starting dates.
    """
    segments = []
    total = 0
    for lead in leads:
        previous = total
        for index, group in enumerate(groups):
            count, keep = group.eligible(lead)
            if count:
                segments.append(
                    (lead, index, keep, slice(total, total + count))
                )
                total += count
        _example_share.check(groups, lead, total - previous)

    if budget is not None:
        segments, total = training_budget.sample(
            groups, segments, total, budget
        )
    lead, index, _, _ = segments[0]
    group = groups[index]
    width = sum(feature.shape[-1] for feature in group.features(lead))
    design = np.empty((total, width + int(stacked)))
    targets = np.empty(total)
    weights = None if group.weights is None else np.empty(total)
    positive = set()
    for lead, index, keep, span in segments:
        source = groups[index]
        source.write(lead, keep, design[span], targets[span])
        if weights is not None:
            rows = source.origins.shape[1] - lead
            values = source.weights[:, -rows:]
            weights[span] = values.ravel() if keep is None else values[keep]
            if (weights[span] > 0).any():
                positive.add(lead)
        if stacked:
            design[span, -1] = lead
    if weights is not None:
        for lead in leads:
            if lead not in positive:
                raise ValueError(f"No positive sample_weight for lead {lead}")
    return Batch(design, targets, segments, weights, group.same_units)


def train(
    groups: abc.Sequence[Training],
    estimator: Any,
    leads: abc.Sequence[int],
    *,
    stacked: bool = False,
    budget: training_budget.TrainingBudget | None = None,
) -> tuple[Any, int]:
    """Fits one estimator across histories and optionally across leads."""
    rows = batch(groups, leads, stacked=stacked, budget=budget)
    return rows.fit(estimator), len(rows.targets)
