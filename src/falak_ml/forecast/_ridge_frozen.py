# SPDX-License-Identifier: SUL-1.0
"""Reuses pooled regressions with worker-local observation histories."""

import dataclasses
from typing import Any

from sklearn import linear_model

from falak_ml.forecast import _booster_archive, _booster_tables
from falak_ml.forecast import _distributed_transforms as target_ops
from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _ridge_tails as tails
from falak_ml.forecast import _ridge_windows as windows
from falak_ml.forecast import _tree_tables, persistence

# Only send the fixed design and estimators, never the fitted lag buffers.
# pylint: disable=protected-access


def recipe(
    state: pooled.Local | None, horizon: int, options: dict[str, Any]
) -> pooled.Recipe:
    """Uses the original feature order and drops training-only options."""
    if state is None:
        return pooled.recipe(horizon=horizon, **options)
    if (
        not target_ops.supported(state)
        or getattr(state, "_selected", ())
        or not all(
            isinstance(model, (linear_model.Ridge, persistence._Linear))
            for model in target_ops.inner(state)._estimators
        )
    ):
        raise TypeError(
            "fitted must be a fitted Ridge with optional differences or log1p"
        )
    return _design(state, horizon, options)


def regression(
    state: pooled.Local, horizon: int, as_of: Any
) -> tuple[pooled.Local, pooled.Recipe]:
    """Exports coefficients or tree tables before contacting workers."""
    if not target_ops.supported(state) or getattr(state, "_selected", ()):
        raise TypeError(
            "Use fitted regression with optional fixed differences or log1p"
        )
    base = target_ops.inner(state)
    options = {} if as_of is None else {"as_of": as_of}
    recipe_info = _booster_archive.describe(base._model.estimator)
    if recipe_info is None:
        trees = tuple(_tree_tables.convert(item) for item in base._estimators)
    else:
        trees = tuple(
            _booster_tables.convert(item, recipe_info["family"])
            for item in base._estimators
        )
    if any(tree is None for tree in trees):
        try:
            # Use the same numeric format for native and restored fits.
            # An archive may contain coefficients without the solver's name.
            estimators = tuple(
                target_ops.Affine(**vars(persistence._linear(item)))
                for item in base._estimators
            )
        except ValueError as exc:
            raise TypeError(
                "Expected a fitted linear model or a portable tree ensemble"
            ) from exc
    else:
        if len({(t.engine, t.average, t.width) for t in trees}) != 1:
            raise ValueError("Incompatible tree families or feature layouts")
        estimators = trees
    return (
        target_ops.replace(state, _estimators=estimators),
        _design(state, horizon, options),
    )


def _design(
    state: pooled.Local, horizon: int, options: dict[str, Any]
) -> pooled.Recipe:
    """Extracts feature construction without the original estimator object."""
    target = getattr(state, "_recipe", None)
    state = target_ops.inner(state)
    schema = state._schema
    if schema.vocabulary or schema.known_by_horizon:
        raise ValueError(
            "Use numeric features shared across all leads with fitted"
        )
    if options.keys() - {"as_of"}:
        raise ValueError("Only as_of may override ridge options with fitted")
    base = pooled.recipe(horizon=horizon, **options)
    model = dataclasses.replace(state._model, estimator=base.model.estimator)
    return dataclasses.replace(
        base,
        model=model,
        schema=schema,
        differences=target.lags if target else (),
        log1p=target.log1p if target else False,
    )


def models(
    state: pooled.Local,
    request: windows.Request,
    plan: windows.Plan,
) -> tuple:
    """Checks all issue dates and the full bridge before dispatching work."""
    state = target_ops.inner(state)
    if min(plan.origins) < state.origin:
        raise ValueError(
            "Each issue date must be on or after the fitted origin"
        )
    gap = plan.max_gap
    if not request.per_series:
        gap = max(
            tails.steps(stop, origin, request.spec.schema.freq)
            for stop, origin in zip(plan.stops, plan.origins, strict=True)
        )
    steps = request.spec.horizon + gap
    leads, _ = state._grid(steps)
    if len(leads) != steps:
        raise ValueError(
            "Fitted leads must cover every bridge and forecast step"
        )
    return ((state._estimators, state.training_rows),) * len(plan.origins)
