# SPDX-License-Identifier: SUL-1.0
"""Fit independent regressors on one pooled training matrix at a time."""

from collections import abc
import contextlib
import dataclasses
import functools
import itertools
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _model_costs
from falak_ml.forecast import _pooled
from falak_ml.forecast import _recursive_fitted
from falak_ml.forecast import _side_by_side
from falak_ml.forecast import _validation
from falak_ml.forecast import polars_options
from falak_ml.forecast.regression import (
    _checked,
    _Regression,
    regression,
)
from falak_ml.forecast.transforms import _Transform

if TYPE_CHECKING:
    from falak_ml.forecast.fitted import PreparedRegression


def to_frame(prepared: "PreparedRegression") -> pd.DataFrame:
    """Collect training labels and named features in estimator order."""
    # pylint: disable=protected-access
    rows = []
    for batch in prepared._batches():
        keys = design.records(batch, prepared._groups, prepared._ids)
        if prepared._transformation is not None:
            keys["actual"] = prepared._transformation.actual(keys)
        keys["target"] = batch.targets
        if batch.weights is not None:
            keys["sample_weight"] = batch.weights
        features = pd.DataFrame(batch.design, columns=prepared.feature_names)
        rows.append(pd.concat((keys, features), axis=1))
    return pd.concat(rows, ignore_index=True)


def training_leads(
    horizon: int | abc.Sequence[int], strategy: str, output_chunk_shift: int = 0
) -> abc.Sequence[int]:
    """Converts dense or selected leads to increasing, one-based offsets."""
    if (
        not isinstance(output_chunk_shift, (int, np.integer))
        or isinstance(output_chunk_shift, (bool, np.timedelta64))
        or output_chunk_shift < 0
    ):
        raise ValueError("output_chunk_shift must be a nonnegative integer")
    if output_chunk_shift and strategy not in ("direct", "stacked"):
        raise ValueError("output_chunk_shift requires direct or stacked")
    if isinstance(horizon, (abc.Sequence, np.ndarray)):
        if output_chunk_shift:
            raise ValueError("Use integer horizon with output_chunk_shift")
        if strategy == "recursive":
            raise ValueError("Use direct or stacked for selected leads")
        if isinstance(horizon, np.ndarray) and horizon.ndim != 1:
            raise ValueError("Expected a one-dimensional sequence of leads")
        leads = tuple(_validation.positive(h, "lead") for h in horizon)
        if not leads or sorted(set(leads)) != list(leads):
            raise ValueError("Expected strictly increasing positive leads")
        return leads
    start = int(output_chunk_shift) + 1
    return range(start, start + _validation.positive(horizon, "horizon"))


def unwrap(model: Any) -> tuple[_Regression, _Transform | None]:
    """Separate a regression from the target transform around it."""
    recipe = model if isinstance(model, _Transform) else None
    if recipe is not None:
        model = recipe.model
    elif model is None:
        model = regression()
    if not isinstance(model, _Regression):
        raise TypeError("Expected a forecast.regression model")
    return model, recipe


def complete_leads(
    leads: abc.Sequence[int], size: int
) -> tuple[abc.Sequence[int], tuple[int, ...]]:
    """Fill in the path to the last lead and note which dates to return."""
    if len(leads) == leads[-1]:
        return leads, ()
    if leads[-1] > size:
        raise ValueError("Insufficient history to fit intermediate leads")
    return range(1, leads[-1] + 1), tuple(leads)


@dataclasses.dataclass
class Training:
    """Collect one regression's learners and original training predictions."""

    model: _Regression
    options: abc.Mapping[str, Any]
    learners: list[Any] = dataclasses.field(default_factory=list)
    counts: list[int] = dataclasses.field(default_factory=list)
    rows: list[pd.DataFrame] = dataclasses.field(default_factory=list)

    def record(
        self,
        batch: _pooled.Batch,
        groups: list[design.Block],
        ids: tuple[str, ...],
        steps: int,
        shared: bool,
    ) -> None:
        """Evaluate the latest learner without disturbing another fit."""
        learner = self.learners[-1]
        inputs = batch.design.copy() if shared else batch.design
        predictions = _checked(learner, inputs)
        self.rows.append(design.records(batch, groups, ids, predictions))
        if steps > 1:
            for _, index, mask, span in batch.segments:
                self.rows.extend(
                    _recursive_fitted.replay(
                        self.model,
                        learner,
                        groups[index],
                        ids,
                        steps,
                        mask,
                        predictions[span],
                    )
                )


def train(
    recipe: _Regression,
    models: polars_options.Models,
    fit_kwargs: polars_options.FitOptions | None,
    batches: abc.Iterator[_pooled.Batch],
    groups: list[design.Block],
    ids: tuple[str, ...],
    steps: int,
) -> dict[str, Training]:
    """Check the complete lineup before materializing any training rows."""
    if models is None:
        raise ValueError("models must map names to regressors")
    lineup = polars_options.resolve_models(models)
    options = polars_options.fit_options(lineup, fit_kwargs)
    states = {}
    for name, estimator in lineup.items():
        if not isinstance(
            estimator, base.BaseEstimator
        ) or not base.is_regressor(estimator):
            raise ValueError("Expected a scikit-learn regressor instance.")
        model = dataclasses.replace(recipe, estimator=estimator)
        states[name] = Training(model, options.get(name, {}))
    shared = len(states) > 1
    preserve = shared or bool(steps)
    for batch, learners in _learn(batches, states, preserve):
        for state, learner in zip(states.values(), learners, strict=True):
            state.learners.append(learner)
            state.counts.append(len(batch.targets))
            if steps:
                state.record(batch, groups, ids, steps, shared)
    return states


def _fits(
    batch: _pooled.Batch, states: dict[str, Training], preserve: bool
) -> list[functools.partial]:
    """Prepares one fit per learner on the same batch."""
    return [
        functools.partial(
            batch.fit,
            state.model.estimator,
            preserve=preserve,
            fit_kwargs=state.options,
        )
        for state in states.values()
    ]


def _learn(
    batches: abc.Iterator[_pooled.Batch],
    states: dict[str, Training],
    preserve: bool,
) -> abc.Iterator[tuple[_pooled.Batch, list[Any]]]:
    """Fits every learner on each batch, in other processes if that helps."""
    seconds = sum(
        _model_costs.one_fit(state.model.estimator) for state in states.values()
    )
    first = next(batches)
    batches = itertools.chain([first], batches)
    if seconds and len(first.targets) <= _model_costs.ROWS:
        batches = list(batches)
        calls = [c for b in batches for c in _fits(b, states, preserve)]
        ahead = _side_by_side.ahead(calls, seconds * len(batches))
        if ahead is not None:
            yield from _collect(ahead, batches, len(states))
            return
    for batch in batches:
        yield batch, [call() for call in _fits(batch, states, preserve)]


def _collect(ahead, batches, count):
    """Returns the learners of other processes to their batches."""
    with contextlib.closing(ahead):
        for index, batch in enumerate(batches):
            span = range(index * count, (index + 1) * count)
            yield batch, [ahead.take(position)[0] for position in span]
