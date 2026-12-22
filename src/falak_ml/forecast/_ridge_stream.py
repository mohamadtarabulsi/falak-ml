# SPDX-License-Identifier: SUL-1.0
"""Small, per-ID contexts for repeated forecasts on remote workers."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_transforms as target_ops
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ridge_frozen as frozen
from falak_ml.forecast import _validation
from falak_ml.forecast import fitted, panel, transfer

# The worker uses the same checked state transitions as the local workflow.
# pylint: disable=protected-access


@dataclasses.dataclass(frozen=True)
class Buffer:
    """Holds one series without coefficients or raw training observations."""

    origin: pd.Timestamp
    reference: np.ndarray
    context: design.Context
    anchors: target_ops.Anchors | None = None


@dataclasses.dataclass(frozen=True)
class Core:
    """Shares coefficients separately from the series' changing lag buffers."""

    recipe: pooled.Recipe
    origin: pd.Timestamp
    leads: tuple[int, ...]
    estimators: tuple[Any, ...]
    counts: tuple[int, ...]

    def start(self, data: pd.DataFrame) -> Buffer:
        """Initializes fresh lags and any fixed scaling from one history."""
        schema = self.recipe.schema
        history = schema.history(data)
        history, anchors = target_ops.Recipe(
            self.recipe.differences, self.recipe.log1p
        ).apply(history, self.recipe.model)
        ids, context, origin, reference = transfer.prepare(
            history, schema, self.recipe.model, self.origin, frozenset()
        )
        if len(ids) != 1:
            raise ValueError("Each buffer requires exactly one series")
        # Break links to slices of long training arrays on the worker.
        return Buffer(origin, reference, copy.deepcopy(context), anchors)

    def _local(self, uid: str, buffer: Buffer) -> pooled.Local:
        """Binds the shared coefficients to one fixed context."""
        base = fitted.FittedRegression(
            self.recipe.model,
            self.recipe.schema,
            (uid,),
            self.leads,
            self.estimators,
            self.counts,
            buffer.context,
            buffer.origin,
            buffer.reference,
        )
        return target_ops.wrap(base, buffer.anchors)

    def future(
        self,
        uid: str,
        buffer: Buffer,
        horizon: int | None,
        supplied: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Lists unfilled future keys at the series' own origin."""
        local = self._local(uid, buffer)
        if supplied is None:
            return local.make_future_dataframe(horizon)
        return local.get_missing_future(supplied, horizon)

    def advance(self, uid: str, buffer: Buffer, data: pd.DataFrame) -> Buffer:
        """Advances one series and preserves the previous buffer."""
        local = self._local(uid, buffer)
        local.update(data)
        base = target_ops.inner(local)
        return Buffer(
            base.origin,
            base._reference,
            base._context,
            target_ops.capture(local),
        )

    def check(self, horizon: int, future: bool) -> int:
        """Validates the prediction request before dispatch."""
        horizon = _validation.positive(horizon, "horizon")
        if future != bool(self.recipe.schema.known):
            raise ValueError("Supply future exactly when using known inputs")
        return horizon

    def predict(
        self,
        uid: str,
        buffer: Buffer,
        horizon: int,
        future: pd.DataFrame | None,
        callbacks: hooks.Callbacks = hooks.Callbacks(),
    ) -> pd.DataFrame:
        """Issues predictions from a read-only snapshot."""
        if future is not None and "y" in future:
            raise ValueError("Future inputs must omit y")
        result = self._local(uid, buffer).predict(
            horizon,
            future=future,
            before_predict=callbacks.before,
            after_predict=callbacks.after,
        )
        result["model"] = target_ops.model_name(self.estimators[0])
        return result


def core(state: pooled.Local, *, regression: bool = False) -> Core:
    """Copies only the reusable portion of a checked, portable fit."""
    if state is None:
        raise ValueError("Supply a fitted regression")
    if regression:
        state, recipe = frozen.regression(state, 1, None)
    else:
        recipe = frozen.recipe(state, 1, {})
    state = target_ops.inner(state)
    return Core(
        recipe,
        state.origin,
        tuple(state._leads),
        state._estimators,
        tuple(state._counts),
    )


def groups(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Splits one nonoverlapping Ray shard, with normalized keys."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Expected a pandas DataFrame with unique columns")
    if frame.empty:
        return {}
    normalized = frame.assign(unique_id=panel._series_ids(frame))
    return dict(tuple(normalized.groupby("unique_id", sort=False)))
