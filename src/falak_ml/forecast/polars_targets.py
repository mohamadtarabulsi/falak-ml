# SPDX-License-Identifier: SUL-1.0
"""Transform released Polars targets and restore forecasts in series order."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any, TYPE_CHECKING

import numpy as np

from falak_ml.forecast import _polars_steps, _target_power, _validation
from falak_ml.forecast import differencing, polars_power
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl


@dataclasses.dataclass(frozen=True)
class Inverse:
    """Scale and final values needed to undo each layer of differences."""

    stats: pl.DataFrame
    anchors: tuple[np.ndarray, ...]
    steps: tuple[str, ...]
    global_transformer: Any = None

    def subset(self, keep: pl.Expr) -> Inverse:
        """Select the matching anchors in the original series order."""
        mask = self.stats.select(keep).to_series().to_numpy()
        return Inverse(
            self.stats.filter(keep),
            tuple(values[mask] for values in self.anchors),
            self.steps,
            self.global_transformer,
        )

    def restore(self, table: pl.DataFrame) -> pl.DataFrame:
        """Undo transforms for paths ordered by model, series and lead."""
        engine = _library("polars")
        values = (
            table["prediction"]
            .to_numpy()
            .reshape(table["model"].n_unique(), self.stats.height, -1)
        )
        with np.errstate(over="ignore", invalid="ignore"):
            anchors = iter(reversed(self.anchors))
            for stage in reversed(self.steps):
                if stage != "difference":
                    values = _polars_steps.undo(
                        stage, values, self.stats, self.global_transformer
                    )
                    continue
                anchor = next(anchors)
                values = values.copy()
                lag = anchor.shape[1]
                for start in range(0, values.shape[2], lag):
                    previous = (
                        anchor
                        if start == 0
                        else values[..., start - lag : start]
                    )
                    block = values[..., start : start + lag]
                    block += previous[..., : block.shape[2]]
        if not np.isfinite(values).all():
            raise ValueError("Inverse transform exceeds numeric range")
        return table.with_columns(prediction=engine.Series(values.ravel()))


def _per_series(frame: pl.DataFrame, **values: pl.Expr) -> pl.DataFrame:
    """Aggregate each series alike, whatever the order of the input rows."""
    # Unsorted groups or split columns could change the last digit.
    rows = frame.sort("unique_id", maintain_order=True).rechunk()
    return rows.group_by("unique_id").agg(**values).sort("unique_id")


def _stats(frame: pl.DataFrame, scale: str | bool) -> pl.DataFrame:
    """Compute a separate location and spread from each non-null history."""
    engine = _library("polars")
    y = engine.col("y")
    center, spread = engine.lit(0.0), engine.lit(1.0)
    if scale == "robust":
        center = y.median()
        spread = y.quantile(0.75, "linear") - y.quantile(0.25, "linear")
    elif scale == "minmax":
        center, spread = y.min(), y.max() - y.min()
    elif scale == "mean_abs":
        spread = y.abs().mean()
    elif scale:
        center, spread = y.mean(), y.std(ddof=0)
    stats = _per_series(frame, center=center, spread=spread)
    if stats.drop_nulls().height != stats.height:
        raise ValueError("Need released targets for scaling")
    if not all(
        stats.select(engine.col("center", "spread").is_finite().all()).row(0)
    ):
        raise ValueError("Target scaling exceeds numeric range")
    return stats.with_columns(
        spread=engine.when(engine.col("spread") == 0.0)
        .then(1.0)
        .otherwise(engine.col("spread"))
    )


def _normalize(frame: pl.DataFrame, stats: pl.DataFrame) -> pl.DataFrame:
    """Center each series and divide it by its own spread."""
    inputs = frame.select("unique_id", "y").join(
        stats, on="unique_id", maintain_order="left"
    )
    normalized = (inputs["y"] - inputs["center"]) / inputs["spread"]
    if not normalized.is_finite().all():
        raise ValueError("Target scaling exceeds numeric range")
    return frame.with_columns(y=normalized)


def _log(frame: pl.DataFrame) -> pl.DataFrame:
    y = _library("polars").col("y")
    low = frame.filter(y <= -1)
    if low.height:
        raise polars_power.refused("log1p requires targets above -1", low)
    return frame.with_columns(y=y.log1p())


def _trace(frame: pl.DataFrame, lag: int, index: int) -> pl.DataFrame:
    """Keep the value and release subtracted by one difference."""
    engine = _library("polars")
    # First rows look into another series. The difference removes them.
    return frame.with_columns(
        engine.col(name).shift(lag).alias(f"{alias}_{index}")
        for name, alias in (("y", "value"), ("release", "release"))
    )


def _difference(
    frame: pl.DataFrame, origin: int, lag: int
) -> tuple[pl.DataFrame, np.ndarray]:
    """Retain both input release constraints even when one row is trimmed."""
    engine = _library("polars")
    sizes = frame.group_by("unique_id").len("size").sort("size", "unique_id")
    count = sizes.height
    if not count or lag >= sizes["size"][0]:
        name, size = sizes.row(0) if count else (None, 0)
        raise ValueError(
            f"Too little history for differences: {size} observations left "
            f"for lag {lag}. Affected series: {name!r}"
        )
    tail = frame.filter(engine.col("step") >= origin - lag)["y"]
    if tail.null_count():
        raise ValueError("Differencing needs released final observations")
    anchor = tail.to_numpy().reshape(count, lag)
    # Shifting the sorted panel is faster than a window for each series.
    ids = engine.col("unique_id")
    release = engine.col("release")
    result = frame.with_columns(
        y=engine.col("y").diff(lag),
        release=engine.max_horizontal(release, release.shift(lag)),
    ).filter(ids == ids.shift(lag))
    if not result["y"].is_finite().all():
        raise ValueError("Target differences exceed numeric range")
    return result, anchor


@dataclasses.dataclass(frozen=True)
class Targets:
    """Apply a fixed recipe to each series at every forecast origin."""

    differences: tuple[int, ...]
    log1p: bool
    scale: str | bool
    boxcox: bool = False
    global_transformer: Any = None

    order: tuple[str, ...] = ()

    @property
    def steps(self) -> tuple[str, ...]:
        """Use explicit order when provided, default order otherwise."""
        if self.order:
            return self.order
        steps = []
        if self.global_transformer is not None:
            steps.append("global")
        if self.log1p:
            steps.append("log1p")
        if self.boxcox:
            steps.append("boxcox")
        steps.extend("difference" for _ in self.differences)
        if self.scale:
            steps.append("scale")
        return tuple(steps)

    @property
    def active(self) -> bool:
        """Whether to compute per-origin target histories."""
        return bool(
            self.differences
            or self.log1p
            or self.scale
            or self.boxcox
            or self.global_transformer is not None
        )

    def fit_global(self, history: pl.DataFrame, origin: int) -> Targets:
        """Clone the template for this refit and pool only released labels."""
        prefix = self.steps[: self.steps.index("global")]
        if prefix:
            partial = dataclasses.replace(
                self,
                differences=self.differences[: prefix.count("difference")],
                scale=self.scale if "scale" in prefix else False,
                boxcox="boxcox" in prefix,
                log1p="log1p" in prefix,
                global_transformer=None,
                order=prefix,
            )
            history, _ = partial.prepare(history, origin)
        ready = history.filter(
            _library("polars").col("release") <= origin
        ).drop_nulls("y")
        if not ready.height:
            raise ValueError("No released targets for global_transformer")
        transformer, _ = _target_power.fit_checked(
            self.global_transformer, ready["y"].to_numpy()
        )
        return dataclasses.replace(self, global_transformer=transformer)

    def _apply_global(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Transform only observed targets and leave publication gaps null."""
        engine = _library("polars")
        present = frame["y"].is_not_null().to_numpy()
        values = frame["y"].to_numpy().copy()
        values[present] = _target_power.column(
            self.global_transformer.transform, values[present]
        )
        return frame.with_columns(y=engine.Series(values, nan_to_null=True))

    def select(
        self, history: pl.DataFrame, origin: int, season: int
    ) -> tuple[int, ...]:
        """Choose panel-wide differences using only released training values."""
        frame, _ = dataclasses.replace(self, scale=False).prepare(
            history, origin
        )
        size = frame.group_by("unique_id").len()["len"].min()
        if frame["y"].null_count() or size < 8:
            return ()
        if season < 2 or size < 3 * season:
            season = 1
        engine = _library("polars")
        y = engine.col("y")
        votes = _per_series(
            frame,
            level=y.var(ddof=0),
            first=y.diff(1).var(ddof=0),
            season=y.diff(season).var(ddof=0),
            last=y.diff(season).pow(2).mean(),
            drift=engine.mean_horizontal(
                y.diff(step).pow(2).mean()
                for step in differencing.spans(season)
            ),
        )
        if not all(
            votes.select(engine.selectors.float().is_finite().all()).row(0)
        ):
            raise ValueError("Variance exceeds numeric range")
        seasonal = engine.col("last") < engine.col("drift")
        change = engine.when(seasonal).then("season").otherwise("first")
        lags = votes.filter(change < engine.col("level") * 0.5).select(
            engine.when(seasonal).then(season).otherwise(1)
        )
        # Every series has one vote. A majority has to want a difference.
        if 2 * lags.height <= votes.height:
            return ()
        yearly = 2 * (lags.to_series() == season).sum() >= lags.height
        return (season,) if yearly else (1,)

    def prepare(
        self,
        history: pl.DataFrame,
        origin: int,
        stats: pl.DataFrame | None = None,
        *,
        diagnostics: bool = False,
    ) -> tuple[pl.DataFrame, Inverse]:
        """Transform history sorted by series and date up to the origin."""
        engine = _library("polars")
        y = engine.col("y")
        frame = history.with_columns(
            y=engine.when(engine.col("release") <= origin).then(y)
        )
        if stats is not None and not stats["unique_id"].equals(
            frame["unique_id"].unique().sort()
        ):
            raise ValueError("Frozen scale must match series IDs")
        frozen = stats
        powers = None
        anchors = []
        for stage in self.steps:
            if stage == "global":
                frame = self._apply_global(frame)
            elif stage == "log1p":
                frame = _log(frame)
            elif stage == "boxcox":
                powers = (
                    polars_power.estimate(frame) if frozen is None else frozen
                )
                frame = polars_power.transform(frame, powers)
            elif stage == "difference":
                lag = self.differences[len(anchors)]
                if diagnostics:
                    frame = _trace(frame, lag, len(anchors))
                frame, anchor = _difference(frame, origin, lag)
                anchors.append(anchor)
            else:
                if stats is None:
                    stats = _stats(frame, self.scale)
                frame = _normalize(frame, stats)
        if stats is None:
            stats = _stats(frame, False)
        if powers is not None and frozen is None:
            stats = stats.join(powers, on="unique_id", maintain_order="left")
        return frame, Inverse(
            stats, tuple(anchors), self.steps, self.global_transformer
        )


def _check_flags(log1p: Any, boxcox: Any, scale: Any) -> None:
    if not isinstance(log1p, bool):
        raise ValueError("Expected a boolean log1p")
    if not isinstance(boxcox, bool) or (boxcox and log1p):
        raise ValueError("Choose at most one of log1p and boxcox")
    _target_power.check_scale(scale)


def _lags(differences: Any) -> tuple[int, ...]:
    """Read one lag or a flat sequence of lags."""
    if isinstance(differences, (str, bytes)):
        raise ValueError("differences takes positive lags or 'auto'")
    if not isinstance(differences, (abc.Sequence, np.ndarray)):
        differences = (differences,)
    if isinstance(differences, np.ndarray) and differences.ndim != 1:
        raise ValueError("Expected a one-dimensional sequence of differences")
    return tuple(
        _validation.positive(lag, "differences") for lag in differences
    )


def _check_global(targets: Targets, order: tuple[str, ...]) -> None:
    """Combine a global transformer with others only in an explicit order."""
    transformer = targets.global_transformer
    if transformer is None:
        return
    others = dataclasses.replace(targets, global_transformer=None)
    if (others.active and not order) or not _target_power.invertible(
        transformer
    ):
        raise ValueError("Use an invertible global_transformer alone")


def _check_order(targets: Targets, order: tuple[str, ...]) -> None:
    if order and (
        not all(isinstance(x, str) for x in order)
        or sorted(order) != sorted(targets.steps)
    ):
        raise ValueError("Invalid target transform order")


def validate(
    differences: int | abc.Sequence[int],
    log1p: bool,
    scale: str | bool,
    *,
    boxcox: bool = False,
    freeze_scale: bool = False,
    global_transformer: Any = None,
    target_transforms: abc.Sequence[Any] | None = None,
    order: tuple[str, ...] = (),
) -> Targets:
    """Accept fixed positive lags and the supported local scaling rules."""
    _check_flags(log1p, boxcox, scale)
    targets = Targets(
        _lags(differences), log1p, scale, boxcox, global_transformer
    )
    if target_transforms is not None:
        if targets.active or order:
            raise ValueError(
                "Use target_transforms separately from individual transforms"
            )
        return validate(
            **_polars_steps.parse(target_transforms), freeze_scale=freeze_scale
        )
    if not isinstance(freeze_scale, bool) or (
        freeze_scale and not (scale or boxcox)
    ):
        raise ValueError(
            "freeze_scale must be boolean and requires scale or boxcox"
        )
    _check_global(targets, order)
    _check_order(targets, order)
    return dataclasses.replace(targets, order=tuple(order))
