# SPDX-License-Identifier: SUL-1.0
"""Trains shared, portable ridge regressions on partitioned histories."""

from collections import abc
import dataclasses
import numbers
from typing import Any

import numpy as np
import pandas as pd
from sklearn import linear_model

from falak_ml.forecast import _distributed_transforms as target_ops
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _ragged
from falak_ml.forecast import _ridge_reduce as ridge
from falak_ml.forecast import _validation
from falak_ml.forecast import fitted, transforms
from falak_ml.forecast.panel import _timestamps
from falak_ml.forecast.pooled_lags import lag_regression
from falak_ml.forecast.regression import _Regression, regression

# Build the same design and bounded context as the local regression.
# pylint: disable=protected-access
Local = target_ops.Local
DUPLICATES = (
    "Duplicate series IDs across partitions. Keep all rows of a series in "
    "one frame. On Ray, forecast.partition_ray_series brings them together"
)


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Holds the small input and feature contract sent to workers."""

    model: _Regression
    schema: _ragged.Schema
    origin: pd.Timestamp | None
    horizon: int
    sample_weight: str | None
    differences: tuple[int, ...] = ()
    log1p: bool = False
    short: str = "raise"

    @property
    def target(self) -> transforms._Transform | None:
        """Builds a fixed recipe for each worker's released history."""
        if self.differences or self.log1p:
            return transforms.transform(
                self.model, differences=self.differences, log1p=self.log1p
            )
        return None

    def prepare(self, frame: pd.DataFrame) -> fitted.PreparedRegression:
        """Checks complete histories against the requested issue date."""
        prepared = fitted.preprocess_regression(
            frame,
            self.target or self.model,
            horizon=self.horizon,
            freq=self.schema.freq,
            known=self.schema.known,
            static=self.schema.static,
            past=self.schema.past,
            sample_weight=self.sample_weight,
        )
        if prepared._origin != self.origin:
            raise ValueError(
                f"All histories must end one period before as_of={self.origin}"
                f". The period after the last row of {prepared._ids[0]} is "
                f"{prepared._origin}. short='skip' leaves out series that "
                "end early"
            )
        return prepared


@dataclasses.dataclass(frozen=True)
class _State:
    """Stores only what a fitted forecaster needs at the next origin."""

    ids: tuple[str, ...]
    context: design.Context
    reference: np.ndarray
    anchors: target_ops.Anchors | None


def context(prepared: fitted.PreparedRegression) -> _State:
    """Retains the inverse boundary without returning target histories."""
    applied = prepared._transformation
    anchors = None
    if applied is not None:
        last = applied.targets.last()
        anchors = target_ops.Anchors(applied.states, last)
    return _State(
        prepared._ids,
        design.context(prepared._groups, prepared._model.spec),
        prepared._reference,
        anchors,
    )


@dataclasses.dataclass(frozen=True)
class Partial:
    """Contains per-lead factors and the bounded context for a set of IDs."""

    summaries: tuple[ridge.Summary | None, ...]
    states: list[_State]
    releases: bool


def summarize(frame: pd.DataFrame, spec: Recipe) -> Partial:
    """Reduces features for one batch of complete series."""
    return contract(spec.prepare(frame), "available_at" in frame)


def contract(prepared: fitted.PreparedRegression, releases: bool) -> Partial:
    """Reduces a reusable design while retaining its prediction context."""
    return Partial(factors(prepared), [context(prepared)], releases)


def factors(
    prepared: fitted.PreparedRegression,
) -> tuple[ridge.Summary | None, ...]:
    """Reduces the design alone when forecast contexts can stay on workers."""
    model = prepared._model
    groups = prepared._groups
    leads = (1,) if model.strategy == "recursive" else prepared._leads
    summaries = []
    for lead in leads:
        summary = None
        for group in groups:
            part = ridge.summarize(
                group.training, lead, model.strategy == "stacked"
            )
            summary = ridge.merge(summary, part)
        summaries.append(summary)
    return tuple(summaries)


def merge(
    left: Partial | str | None, right: Partial | str | None
) -> Partial | str | None:
    """Combines worker results, carrying validation failures to the driver."""
    if left is None or isinstance(right, str):
        return right
    if right is None or isinstance(left, str):
        return left
    if left.releases != right.releases:
        return "Expected available_at in all shards or none"
    pairs = zip(left.summaries, right.summaries, strict=True)
    return Partial(
        tuple(ridge.merge(a, b) for a, b in pairs),
        left.states + right.states,
        left.releases,
    )


def _restore(
    states: list[_State],
) -> _State:
    """Aligns every context array to the same order independent of shuffling."""
    ids = tuple(key for state in states for key in state.ids)
    if len(set(ids)) != len(ids):
        raise ValueError(DUPLICATES)
    order = np.argsort(ids)
    combined = design.Context(
        **{
            field.name: np.concatenate(
                [getattr(item.context, field.name) for item in states]
            )[order]
            for field in dataclasses.fields(design.Context)
        }
    )
    reference = np.concatenate([item.reference for item in states])[order]
    anchors = target_ops.combine([item.anchors for item in states])
    return _State(
        tuple(ids[index] for index in order), combined, reference, anchors
    )


def assemble(
    spec: Recipe,
    state: _State,
    estimators: tuple,
    counts: tuple[int, ...],
    template: Any,
) -> Local:
    """Reconstitutes a portable model with per-series target inversion."""
    base = fitted.FittedRegression(
        dataclasses.replace(spec.model, estimator=template),
        spec.schema,
        state.ids,
        range(1, spec.horizon + 1),
        estimators,
        counts,
        state.context,
        spec.origin,
        state.reference,
    )
    return target_ops.wrap(base, state.anchors)


def penalty(alpha: float) -> linear_model.Ridge:
    """Validates the penalty and creates an unfitted estimator."""
    if (
        not isinstance(alpha, numbers.Real)
        or isinstance(alpha, bool)
        or not np.isfinite(float(alpha))
        or alpha <= 0
    ):
        raise ValueError("alpha must be finite and positive")
    return linear_model.Ridge(alpha=float(alpha), solver="svd")


def _lag_options(
    lag_features: abc.Mapping[str, Any],
    windows: abc.Sequence[int],
    ewm: abc.Sequence[float],
) -> dict[str, Any]:
    """Allow only declarative, portable lag settings in the worker recipe."""
    if not isinstance(lag_features, abc.Mapping):
        raise TypeError("lag_features must be a mapping")
    options = dict(lag_features)
    allowed = {
        "rolling",
        "seasonal",
        "expanding",
        "ewm",
        "statistics",
        "quantiles",
        "offset",
    }
    if not options:
        raise ValueError("lag_features requires at least one feature setting")
    for key in options:
        if key not in allowed:
            raise ValueError(f"Unknown lag_features setting {key!r}")
    if tuple(windows) != (7,) or tuple(ewm) != (0.3,):
        raise ValueError(
            "Use rolling and ewm inside lag_features instead of "
            "custom windows or ewm"
        )
    return options


def recipe(
    *,
    as_of: Any = None,
    horizon: int = 1,
    freq: str = "D",
    alpha: float = 1.0,
    lags: abc.Sequence[int] = (1, 2, 7),
    windows: abc.Sequence[int] = (7,),
    ewm: abc.Sequence[float] = (0.3,),
    lag_features: abc.Mapping[str, Any] | None = None,
    log1p: bool = False,
    differences: int | abc.Sequence[int] = (),
    strategy: str = "recursive",
    calendar: bool = True,
    scale: bool = True,
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    short: str = "raise",
) -> Recipe:
    """Validates a single contract for all workers and final estimation."""
    if short not in ("raise", "skip"):
        raise ValueError(f"short must be 'raise' or 'skip', not {short!r}")
    horizon = _validation.positive(horizon, "horizon")
    origin = (
        None
        if as_of is None
        else _timestamps(pd.Series([as_of], name="as_of")).iloc[0]
    )
    if lag_features is None:
        build = regression
        features = dict(windows=windows, ewm=ewm)
    else:
        build = lag_regression
        features = _lag_options(lag_features, windows, ewm)
    model = build(
        estimator=penalty(alpha),
        lags=lags,
        strategy=strategy,
        calendar=calendar,
        scale=scale,
        **features,
    )
    schema = _ragged.Schema(
        freq,
        _ragged.names(known),
        _ragged.names(static),
        _ragged.names(past),
        (),
    )
    target = transforms.transform(model, log1p=log1p, differences=differences)
    if target.lags is None:
        raise ValueError("Expected fixed differencing lags")
    return Recipe(
        model,
        schema,
        origin,
        horizon,
        sample_weight,
        target.lags,
        log1p,
        short,
    )


def finish(result: Partial | str | None, spec: Recipe, engine: str) -> Local:
    """Combines worker states with the coefficients from one pooled fit."""
    model = spec.model
    strategy = model.strategy
    alpha = model.estimator.alpha
    if result is None:
        raise ValueError(f"Expected at least one {engine} history")
    if isinstance(result, str):
        raise ValueError(result)

    estimators, counts = ridge.fit(
        result.summaries, strategy == "stacked", float(alpha)
    )
    return assemble(
        spec, _restore(result.states), estimators, counts, model.estimator
    )
