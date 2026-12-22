# SPDX-License-Identifier: SUL-1.0
"""Coordinates shared training cutoffs and pooled predictions across workers."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_transforms as target_ops
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _output
from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _regression_window as window
from falak_ml.forecast import _ridge_reduce as ridge
from falak_ml.forecast import _ridge_tails as tails
from falak_ml.forecast import _validation
from falak_ml.forecast import fitted
from falak_ml.forecast import panel
from falak_ml.forecast import regression_cv

# Reuse the local fold schema, label masks and prediction grid.
# pylint: disable=protected-access

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True)
class Request:
    """Defines live or historical windows on shared or independent dates."""

    spec: pooled.Recipe
    n_windows: int
    step: int | None
    max_history: int | None
    per_series: bool = False
    reuse: bool = False

    @property
    def independent(self) -> bool:
        """Uses series-specific issue dates only with fixed coefficients."""
        return self.per_series and self.reuse and self.spec.origin is None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.n_windows, (int, np.integer))
            or isinstance(self.n_windows, (bool, np.timedelta64))
            or self.n_windows < 0
        ):
            raise ValueError("n_windows must be a nonnegative integer")
        if not isinstance(self.per_series, bool):
            raise ValueError("per_series must be a boolean")
        if (
            self.per_series
            and not self.independent
            and (self.n_windows or self.spec.origin is None)
        ):
            raise ValueError(
                "per_series requires as_of and n_windows=0 or fitted alone"
            )
        if self.step is not None:
            _validation.positive(self.step, "step")
        if self.max_history is not None:
            _validation.positive(self.max_history, "max_history")


@dataclasses.dataclass(frozen=True)
class Plan:
    """Holds the earliest unavailable date at each common forecast origin."""

    latest_start: pd.Timestamp
    end: pd.Timestamp
    next_date: pd.Timestamp
    explicit: bool
    origins: tuple[pd.Timestamp, ...]
    stops: tuple[pd.Timestamp, ...]
    ids: frozenset[str]
    max_gap: int = 0
    independent: bool = False


def _panels(
    frame: pd.DataFrame, request: Request
) -> abc.Iterator[tuple[pd.DataFrame, panel.Panel]]:
    """Validates dense histories together when their date ranges match."""
    schema = request.spec.schema
    if not frame.columns.is_unique or frame.columns.nlevels != 1:
        raise ValueError("Expected distinct column names")
    if "ds" not in frame:
        raise ValueError("Missing columns: ['ds']")
    frame = frame.reset_index(drop=True)
    dates = panel._timestamps(frame["ds"])
    ids = panel._series_ids(frame)
    grouped = dates.groupby(ids, sort=False)
    ranges = [grouped.transform("min"), grouped.transform("size")]
    for _, batch in frame.groupby(
        ids if request.per_series else ranges, sort=False
    ):
        yield batch, panel.prepare(batch, freq=schema.freq, known=schema.known)


def scan(
    frame: pd.DataFrame, request: Request, *, check_ids: bool
) -> Plan | str | None:
    """Finds the unpublished tail per fold and checks the local calendar."""
    if not isinstance(frame, pd.DataFrame):
        return "Expected a pandas DataFrame on each worker"
    if len(frame.index) == 0:
        return None
    if "unique_id" not in frame:
        return "Expected unique_id on every worker"
    try:
        plan = None
        for _, local in _panels(frame, request):
            dates = _schedule(
                local, request, check_ids, "available_at" in frame
            )
            plan = merge(plan, dates)
        return plan
    except (TypeError, ValueError) as error:
        return str(error)


def _schedule(
    local: panel.Panel, request: Request, check_ids: bool, explicit: bool
) -> Plan | str:
    """Finds a group's available prefix at each decision date."""
    if request.per_series and not request.independent:
        origin = request.spec.origin
        return Plan(
            local.dates[0],
            origin,
            origin,
            explicit,
            (origin,),
            (origin,),
            frozenset(local._rows["unique_id"]) if check_ids else frozenset(),
            tails.gap(local, origin),
        )
    if (
        request.spec.origin is not None
        and local.next_date != request.spec.origin
    ):
        return "The next common date must match as_of"
    origins = _output.schedule(
        local,
        request.spec.horizon,
        int(request.n_windows),
        request.step,
        live=not request.n_windows,
    )
    rows = local._rows
    stops = []
    for origin in origins:
        late = rows.loc[rows["available_at"] >= origin, "ds"]
        stop = origin if late.empty else late.min()
        if stop <= local.dates[0]:
            return "No common published history before origin"
        stops.append(stop)
    gap = 0
    if request.independent:
        gap = max(
            tails.steps(stop, origin, local.freq)
            for stop, origin in zip(stops, origins, strict=True)
        )
    return Plan(
        local.dates[0],
        local.dates[-1],
        local.next_date,
        explicit,
        tuple(origins),
        tuple(stops),
        frozenset(rows["unique_id"]) if check_ids else frozenset(),
        gap,
        request.independent,
    )


def merge(
    left: Plan | str | None, right: Plan | str | None
) -> Plan | str | None:
    """Combines cutoff dates before any worker starts training."""
    if left is None or isinstance(right, str):
        return right
    if right is None or isinstance(left, str):
        return left
    if left.explicit != right.explicit:
        return "Expected available_at in all shards or none"
    if left.ids & right.ids:
        return pooled.DUPLICATES
    if left.independent:
        # Only the earliest issue date and longest bridge constrain a
        # frozen fit. Each worker reconstructs its own window schedule.
        return dataclasses.replace(
            left,
            origins=tuple(map(min, left.origins, right.origins)),
            ids=left.ids | right.ids,
            max_gap=max(left.max_gap, right.max_gap),
        )
    if (left.end, left.next_date, left.origins) != (
        right.end,
        right.next_date,
        right.origins,
    ):
        first, last = sorted((left.end, right.end))
        return (
            "All series must share a common observed end date. Some end at "
            f"{first} and some at {last}. For series that stop at different "
            "times pass per_series=True and as_of"
        )
    latest_start = max(left.latest_start, right.latest_start)
    stops = tuple(map(min, left.stops, right.stops))
    if min(stops) <= latest_start:
        return "No common published history before origin"
    return dataclasses.replace(
        left,
        latest_start=latest_start,
        stops=stops,
        ids=left.ids | right.ids,
        max_gap=max(left.max_gap, right.max_gap),
    )


def compact(plan: Plan | str | None) -> Plan | str | None:
    """Discards worker-side uniqueness checks before returning to the driver."""
    if isinstance(plan, Plan):
        return dataclasses.replace(plan, ids=frozenset())
    return plan


def checked(plan: Plan | str | None) -> Plan:
    """Raises ordinary input errors on the driver."""
    if plan is None:
        raise ValueError("Expected at least one nonempty history")
    if isinstance(plan, str):
        raise ValueError(plan)
    return plan


def _folds(
    frame: pd.DataFrame, local: panel.Panel, request: Request, plan: Plan
) -> abc.Iterator[tuple[fitted.PreparedRegression, pd.DataFrame, pd.DataFrame]]:
    """Replays the global cutoffs while retaining the local release metadata."""
    spec = request.spec
    schema = spec.schema
    source = regression_cv._indexed_inputs(frame.reset_index(drop=True))
    inputs = regression_cv._Inputs(
        source, schema.known, (), spec.sample_weight, spec.horizon
    )
    roles = window.Roles(schema.static, schema.past, ())
    if request.independent:
        dates = checked(_schedule(local, request, False, plan.explicit))
        if (
            min(dates.origins) < min(plan.origins)
            or dates.max_gap > plan.max_gap
        ):
            raise ValueError("Input changed during distributed prediction")
        plan = dates
    for origin, stop in zip(plan.origins, plan.stops, strict=True):
        fold = local
        if request.per_series and not request.independent:
            fold = tails.extend(local, origin)
        elif stop < origin:
            # Exclude the same tail on every worker. Only the first excluded
            # row needs a barrier. Keep the actual publication times intact.
            rows = local._rows.copy()
            rows.loc[rows.ds == stop, "available_at"] = origin
            fold = dataclasses.replace(local, _rows=rows)
        history, future = fold.window(
            origin,
            spec.horizon,
            max_history=request.max_history,
            include_releases=True,
        )
        if not request.per_series and future.ds.iloc[0] != stop:
            raise ValueError("Input changed during distributed prediction")
        future.attrs["forecast_origin"] = origin
        scored = _output.annotate(future[_KEYS], history, origin, spec.horizon)
        attached = roles.attach(history, source, schema.freq, schema.known, ())
        prepared = window.prepare(
            spec.model,
            spec.target,
            inputs.training(history, origin),
            future,
            attached,
            inputs.leads(future.ds.nunique()),
            spec.sample_weight,
        )
        if request.n_windows:
            labels = local.frame[_KEYS + ["y", "available_at"]]
            scored = scored.join(
                labels.rename(columns={"y": "actual"}).set_index(_KEYS),
                on=_KEYS,
                validate="1:1",
            )
        yield prepared, future, scored


def contract(
    frame: pd.DataFrame, request: Request, plan: Plan
) -> tuple | str | None:
    """Sends only per-fold, per-lead QR factors to the reduction tree."""
    if len(frame.index) == 0:
        return None
    try:
        total = None
        for batch, local in _panels(frame, request):
            folds = _folds(batch, local, request, plan)
            if request.per_series:
                # Use the same lead grid in every partition. Each series
                # retains its own simulated publication delay in training.
                prepared = next(folds)[0]
                leads = range(1, plan.max_gap + request.spec.horizon + 1)
                factors = (
                    pooled.factors(dataclasses.replace(prepared, _leads=leads)),
                )
            else:
                factors = tuple(pooled.factors(fold) for fold, _, _ in folds)
            total = combine(total, factors)
        return total
    except (TypeError, ValueError) as error:
        return str(error)


def combine(
    left: tuple | str | None, right: tuple | str | None
) -> tuple | str | None:
    """Merges corresponding folds without mixing origin-specific training."""
    if left is None or isinstance(right, str):
        return right
    if right is None or isinstance(left, str):
        return left
    return tuple(
        tuple(ridge.merge(a, b) for a, b in zip(first, second, strict=True))
        for first, second in zip(left, right, strict=True)
    )


def solve(total: tuple | str | None, request: Request) -> tuple:
    """Fits one shared regression per historical origin or for live use."""
    if total is None or isinstance(total, str):
        raise ValueError(total or "Missing training data")
    model = request.spec.model
    return tuple(
        ridge.fit(factors, model.strategy == "stacked", model.estimator.alpha)
        for factors in total
    )


def predict(
    frame: pd.DataFrame,
    request: Request,
    plan: Plan,
    models: tuple,
    callbacks: hooks.Callbacks = hooks.Callbacks(),
) -> pd.DataFrame:
    """Applies shared coefficients locally and removes bridge rows."""
    if len(frame.index) == 0:
        return pd.DataFrame()
    outputs = []
    for batch, local in _panels(frame, request):
        folds = _folds(batch, local, request, plan)
        outputs.extend(_predictions(folds, models, callbacks))
    return pd.concat(outputs, ignore_index=True).sort_values(
        ["origin", *_KEYS], ignore_index=True
    )


def _predictions(
    folds: abc.Iterator, models: tuple, callbacks: hooks.Callbacks
) -> abc.Iterator[pd.DataFrame]:
    """Applies each shared fit to series with a common start date."""
    for (prepared, future, scored), (estimators, counts) in zip(
        folds, models, strict=True
    ):
        state = fitted.FittedRegression(
            prepared._model,
            prepared._schema,
            prepared._ids,
            prepared._leads,
            estimators,
            counts,
            design.context(prepared._groups, prepared._model.spec),
            prepared._origin,
            prepared._reference,
        )
        leads, dates = state._grid(len(prepared._leads))
        if prepared._transformation is not None:
            state = prepared._transformation.wrap(state)
        predictions = state._predict_frame(
            future, leads, dates, callbacks.before, callbacks.after
        )
        values = _output.aligned(future[_KEYS], predictions)
        scored["model"] = target_ops.model_name(estimators[0])
        scored["prediction"] = values[scored.index]
        yield scored
