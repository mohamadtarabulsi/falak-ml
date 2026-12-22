# SPDX-License-Identifier: SUL-1.0
"""Shared lead selection and Dask booster fitting from prepared rows."""

from collections import abc
import copy
import dataclasses

import pandas as pd

from falak_ml.forecast import _distributed_fit as training
from falak_ml.forecast import _distributed_matrix as matrix
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast import _ragged
from falak_ml.forecast import _tree_tables
from falak_ml.forecast import fitted
from falak_ml.forecast.pooled import _dependencies, _parameters, _Pooled
from falak_ml.forecast.regression import _Regression

# Reuse local fitted state and its exact lead validation.
# pylint: disable=protected-access


@dataclasses.dataclass(frozen=True)
class Plan:
    """Separates prediction dates, visible output and booster leads."""

    leads: abc.Sequence[int]
    selected: tuple[int, ...]
    train: abc.Sequence[int]


def plan(horizon: int | abc.Sequence[int], config: _Pooled) -> Plan:
    """Keeps intermediate levels when sparse differences need inversion."""
    leads = fitted._training_leads(horizon, config.strategy)
    selected = ()
    if config.differences and len(leads) != leads[-1]:
        selected = tuple(leads)
        leads = range(1, leads[-1] + 1)
    return Plan(
        leads, selected, (1,) if config.strategy == "recursive" else leads
    )


def prepare(
    config: _Pooled,
    schedule: Plan,
    weighted: bool,
    build: abc.Callable[[int], list],
) -> abc.Iterator[tuple[list, matrix.Matrix]]:
    """Streams one lead at a time unless the caller elects to cache."""
    _, arrays, lightgbm = _dependencies()
    matrix.check(_parameters(config.estimator, lightgbm))
    for lead in schedule.train:
        blocks = build(lead)
        yield blocks, training.prepare(config, blocks, arrays, weighted, lead)


def prior(
    previous: fitted.FittedRegression | None, lead: int
) -> _tree_tables.Forest | None:
    """Looks up the checkpoint tree block for the exact training lead."""
    if previous is None:
        return None
    index = previous._leads.index(lead)
    return previous._estimators[index]


def fit(
    config: _Pooled,
    learner: _Regression,
    schema: _ragged.Schema,
    ids: tuple[str, ...],
    origin: pd.Timestamp,
    schedule: Plan,
    matrices: abc.Iterable[matrix.Matrix],
    previous: fitted.FittedRegression | None = None,
) -> targets.Local:
    """Fits independent boosters against the same observed lag context."""
    _, arrays, lightgbm = _dependencies()
    params = _parameters(config.estimator, lightgbm)
    matrix.check(params)
    forests = []
    counts = []
    rows = None
    for lead, rows in zip(schedule.train, matrices, strict=True):
        earlier = prior(previous, lead)
        forests.append(
            rows.fit(
                config.client, arrays, lightgbm, copy.copy(params), earlier
            )
        )
        counts.append(rows.count)
    if rows is None:
        raise ValueError("Expected at least one lead")
    local = fitted.FittedRegression(
        learner,
        schema,
        ids,
        schedule.leads,
        tuple(forests),
        tuple(counts),
        rows.context,
        origin,
        rows.reference,
        _reserved=frozenset() if previous is None else previous._reserved,
    )
    return targets.wrap(local, rows.anchors, schedule.selected)
