# SPDX-License-Identifier: SUL-1.0
"""Create and select release-aware histories for Polars regression."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import (
    _polars_calendar,
    _horizon_features,
    polars_alignment,
    polars_dates,
    polars_grid,
    polars_group,
    polars_input,
    polars_targets,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True)
class Plan:
    """Feature definitions shared by training, prediction and updates."""

    fields: polars_input.Columns
    lags: polars_group.Features
    strategy: str
    leads: abc.Sequence[int]
    freq: str | int
    max_history: int | None
    targets: polars_targets.Targets
    freeze_scale: bool = False
    known_by_horizon: _horizon_features.Plan = ()
    dates: polars_dates.Dates = polars_dates.Dates()

    def with_selection(
        self, selection: _horizon_features.Selection | None
    ) -> Plan:
        """Validate the known columns used to forecast each fitted lead."""
        selected = _horizon_features.normalize(
            selection, self.fields.known, self.training_leads, self.strategy
        )
        self.lags.validate(self.fields.known, selected)
        return dataclasses.replace(self, known_by_horizon=selected)

    def mask(
        self, rows: pl.DataFrame, *, lead: int | None = None
    ) -> pl.DataFrame:
        """Mask excluded columns before evaluating availability or inference."""
        if not self.known_by_horizon:
            return rows
        engine = _library("polars")
        if lead is not None:
            names = dict(self.known_by_horizon).get(lead, self.fields.known)
            return rows.with_columns(
                engine.lit(0.0).alias(key)
                for key in self.fields.known
                if key not in names
            )
        expressions = []
        for key in self.fields.known:
            excluded = [
                h for h, names in self.known_by_horizon if key not in names
            ]
            if excluded:
                expressions.append(
                    engine.when(engine.col("horizon").is_in(excluded))
                    .then(0.0)
                    .otherwise(engine.col(key))
                    .alias(key)
                )
        ignored = [h for h, names in self.known_by_horizon if not names]
        if ignored:
            # A lead that consumes no covariates has no release to check.
            expressions.append(
                engine.when(engine.col("horizon").is_in(ignored))
                .then(engine.col("ds"))
                .otherwise(engine.col("known_at"))
                .alias("known_at")
            )
        return rows.with_columns(expressions)

    @property
    def training_leads(self) -> abc.Sequence[int]:
        """Learn intermediate steps for inverting differences."""
        if self.targets.differences:
            return range(1, self.horizon + 1)
        return self.leads

    @property
    def horizon(self) -> int:
        """Furthest target, including skipped periods."""
        return self.leads[-1]

    def required(self, grid: pl.DataFrame) -> pl.DataFrame:
        """Retain any intermediate dates needed for recursive feedback."""
        if (
            self.strategy == "recursive"
            or len(self.training_leads) == self.horizon
        ):
            return grid
        return grid.filter(grid["horizon"].is_in(self.leads))

    @property
    def width(self) -> int | None:
        """Max retained observations for checkpointing and prediction."""
        if self.targets.active:
            return self.max_history
        width = self.lags.width
        if self.max_history is None or width is None:
            return self.max_history if width is None else width
        return min(width, self.max_history)

    @property
    def history(self) -> list[str]:
        """Input columns required to rebuild lag state."""
        observed = [*_KEYS, "y", "available_at", *self.fields.extra]
        return [*observed, *self.fields.groups, *self.lags.published]

    def transform(
        self,
        history: pl.DataFrame,
        origin: int,
        stats: pl.DataFrame | None = None,
    ) -> tuple[pl.DataFrame, polars_targets.Inverse]:
        """Check each past input's own publication date before differencing."""
        if self.targets.differences and self.fields.past:
            engine = _library("polars")
            ready = engine.col("release") <= engine.col("step") + 1
            history = history.with_columns(
                [
                    engine.when(ready).then(engine.col(key)).alias(key)
                    for key in self.fields.past
                ]
            )
        return self.targets.prepare(history, origin, stats)

    def features(
        self, history: pl.DataFrame, origin: int, instant: pl.Expr
    ) -> pl.DataFrame:
        """Construct causal features including a final prediction slot."""
        engine = _library("polars")
        if not self.fields.extra and not self.targets.active:
            dense = polars_grid.point_lags(history, origin, instant, self.lags)
            if dense is not None:
                return dense
        frame = polars_alignment.with_slot(history, origin, instant)
        lags = self.lags.features(frame, origin + 1)
        expressions = []
        for key in self.fields.extra:
            source = engine.col(key)
            if key in self.fields.past and not self.targets.differences:
                ready = engine.col("release") <= engine.col("step") + 1
                source = engine.when(ready).then(source)
            expressions.append(source.shift(1).over("unique_id").alias(key))
        features = frame.select(*_KEYS, "step", *expressions).hstack(lags)
        values = engine.exclude(*_KEYS, "step")
        if features.width > 3 and not all(
            features.select(values.is_finite().all()).row(0)
        ):
            raise ValueError("Expected finite lag features")
        return features


def series_ids(ids: abc.Sequence[str | int] | pl.Series) -> list[str]:
    """Normalize and validate ID selections before splitting by origin."""
    engine = _library("polars")
    if isinstance(ids, (str, bytes)) or not isinstance(
        ids, (abc.Sequence, engine.Series, np.ndarray)
    ):
        raise TypeError("Expected a sequence of series IDs")
    if isinstance(ids, np.ndarray) and ids.ndim != 1:
        raise ValueError("Expected a one-dimensional sequence of IDs")
    if len(ids) == 0 or any(
        isinstance(key, bool) or not isinstance(key, (int, str, np.integer))
        for key in ids
    ):
        raise ValueError("Expected nonempty string or integer IDs")
    keys = [str(key) for key in ids]
    if len(set(keys)) != len(keys):
        raise ValueError("Expected distinct series IDs")
    return keys


@dataclasses.dataclass(frozen=True)
class State:
    """Latest observations and issuance rows for one shared origin."""

    history: pl.DataFrame
    features: pl.DataFrame
    grid: pl.DataFrame
    future: pl.DataFrame | None
    origin: int
    normalized: pl.DataFrame | None
    inverse: polars_targets.Inverse | None

    @property
    def instant(self) -> int:
        """First forecast timestamp in integer ticks."""
        return self.grid["origin"].cast(_library("polars").Int64)[0]

    def subset(
        self, plan: Plan, ids: abc.Sequence[str | int] | pl.Series
    ) -> State:
        """Filter a complete set of groups without changing pooled inputs."""
        engine = _library("polars")
        keys = series_ids(ids)
        keep = engine.col("unique_id").is_in(keys)
        selected = self.features.filter(keep)
        if selected.height != len(keys):
            raise ValueError("Unknown series ID")
        for pool in plan.lags.pools:
            if selected.height == self.features.height:
                break
            if pool.local:
                continue
            groups = pool.groups
            if (
                not groups
                or self.history.select(
                    (keep.any().over(groups) != keep).any()
                ).item()
            ):
                raise ValueError("Select complete groups for pooled lags")
        return State(
            self.history.filter(keep),
            selected,
            self.grid.filter(keep),
            self.future.filter(keep) if self.future is not None else None,
            self.origin,
            (
                self.normalized.filter(keep)
                if self.normalized is not None
                else None
            ),
            self.inverse.subset(keep) if self.inverse is not None else None,
        )

    def transfer(
        self,
        plan: Plan,
        history: polars_input.Source,
        reserved: frozenset[str] | None,
    ) -> State:
        """Initialize a new panel on the fitted calendar."""
        fields = dataclasses.replace(plan.fields, known=plan.lags.partitions)
        rows = polars_input.read(history, fields, plan.freq)
        if rows["y"].null_count():
            raise ValueError("Transfer requires complete history")
        if reserved is not None and not reserved.isdisjoint(
            rows["unique_id"].unique()
        ):
            raise ValueError("Transfer requires new series IDs")
        panel = polars_input.align(rows, plan.freq, plan.horizon)
        ticks = panel.dates.cast(_library("polars").Int64)
        _polars_calendar.check_transfer(
            self.instant, ticks[panel.count], plan.freq, ticks[1] - ticks[0]
        )
        stats = None
        if reserved is None:
            if panel.frame["release"].max() > panel.count:
                raise ValueError("All labels must be released before origin")
            keys = ("unique_id", *fields.static, *fields.groups)
            prior = self.history.select(keys).unique().sort("unique_id")
            incoming = rows.select(keys).unique().sort("unique_id")
            if not incoming.equals(prior):
                raise ValueError(
                    "Expected the same IDs, static fields and groups"
                )
            if plan.freeze_scale:
                stats = self.inverse.stats
        return state(plan, panel, panel.count, stats=stats)

    def inputs(
        self, plan: Plan, future: polars_input.Source | None
    ) -> pl.DataFrame:
        """Check the whole future plan against the initial issuance time."""
        known = plan.fields.known
        grid = plan.dates.augment(plan.required(self.grid))
        if not known:
            if future is not None:
                raise ValueError(
                    "A future plan requires selected known covariates"
                )
            return grid
        values = (
            self.future
            if future is None
            else polars_input.read(
                future,
                plan.fields,
                plan.freq,
                future=True,
                allow_missing=bool(plan.known_by_horizon),
            )
        )
        if values is None or not values.select(_KEYS).equals(
            grid.select(_KEYS)
        ):
            raise ValueError("Need future rows for exactly the fitted grid")
        grid = plan.mask(grid.hstack(values.select(*known, "known_at")))
        if any(grid[key].null_count() for key in (*known, "known_at")):
            raise ValueError("Missing known or known_at values")
        ignored = [lead for lead, names in plan.known_by_horizon if not names]
        if (
            (grid["known_at"] >= grid["origin"])
            & ~grid["horizon"].is_in(ignored)
        ).any():
            raise ValueError("known_at must be strictly before origin")
        return grid


def issued(features: pl.DataFrame, origin: int, size: int) -> pl.DataFrame:
    """Ensure every series has usable inputs at a prediction step."""
    engine = _library("polars")
    rows = features.filter(engine.col("step") == origin).drop("step", "ds")
    if rows.drop_nulls().height != size:
        raise ValueError("Unreleased or insufficient history for features")
    return rows


def state(
    plan: Plan,
    panel: polars_input.Panel,
    origin: int,
    features: pl.DataFrame | None = None,
    transformed: tuple[pl.DataFrame, polars_targets.Inverse] | None = None,
    *,
    stats: pl.DataFrame | None = None,
) -> State:
    """Create a prediction state without future observations."""
    engine = _library("polars")
    step = engine.col("step")
    width = plan.width
    start = 0 if width is None else max(0, origin - width)
    history = panel.frame.filter((step < origin) & (step >= start)).select(
        *plan.history, "step", "release"
    )
    normalized = inverse = None
    if plan.targets.active:
        if transformed is None:
            transformed = plan.transform(history, origin, stats)
        normalized, inverse = transformed
        normalized = normalized.select(history.columns)
    if features is None:
        source = history if normalized is None else normalized
        features = plan.features(source, origin, panel.instant(origin))
    ids = panel.frame["unique_id"]
    size = (ids != ids.shift(1)).fill_null(True).sum()
    rows = issued(features, origin, size)
    dates = panel.dates.slice(origin, plan.horizon).to_frame()
    grid = (
        rows.select("unique_id")
        .join(
            dates.with_columns(
                origin=panel.instant(origin),
                horizon=engine.int_range(1, plan.horizon + 1),
            ),
            how="cross",
        )
        .sort(_KEYS)
    )
    future = None
    if plan.fields.known and "known_at" in panel.frame:
        future = panel.frame.filter(
            (step >= origin) & (step < origin + plan.horizon)
        ).select(*_KEYS, *plan.fields.known, "known_at")
        if (
            len(plan.training_leads) < plan.horizon
            and plan.strategy != "recursive"
        ):
            future = future.join(
                plan.required(grid), on=_KEYS, how="semi"
            ).sort(_KEYS)
        if plan.known_by_horizon:
            future = (
                plan.mask(
                    future.join(
                        grid.select(*_KEYS, "horizon"), on=_KEYS, how="left"
                    )
                )
                .drop("horizon")
                .sort(_KEYS)
            )
            if any(
                future[key].null_count()
                for key in (*plan.fields.known, "known_at")
            ):
                raise ValueError("Missing known or known_at values")
    return State(history, rows, grid, future, origin, normalized, inverse)
