# SPDX-License-Identifier: SUL-1.0
"""Prediction and lag state for fitted Polars regressions."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any, TYPE_CHECKING

from falak_ml import _arrays
from falak_ml.forecast import (
    _polars_bands,
    _polars_calendar,
    _remote,
    _types,
    polars_callbacks,
    polars_horizon,
    polars_input,
    polars_retained,
    polars_state,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

_KEYS = ["unique_id", "ds"]
_SORT = ["origin", "model", "unique_id", "ds"]


def _feedback(
    plan: polars_state.Plan,
    history: pl.DataFrame,
    origin: int,
    step: int,
    rows: pl.DataFrame,
    *,
    partial: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Append one model's predictions with releases frozen at issuance."""
    engine = _library("polars")
    if step == origin:
        # Later steps must not unlock real observations after issuance.
        history = history.with_columns(
            release=engine.when(engine.col("release") <= origin)
            .then(engine.col("release"))
            .otherwise(origin + plan.horizon)
        )
    predicted = rows.select(
        *_KEYS,
        *plan.fields.extra,
        *plan.lags.published,
        y="prediction",
        step=engine.lit(step, engine.Int64),
        release=engine.lit(step + 1, engine.Int64),
        available_at="ds",
    )
    if plan.fields.groups:
        membership = history.select("unique_id", *plan.fields.groups).unique()
        predicted = predicted.join(membership, on="unique_id")
    width = plan.lags.width
    if width is not None and step >= width:
        history = history.filter(engine.col("step") > step - width)
    history = history.vstack(predicted.select(history.columns))
    # The synthetic slot uses only step for window membership.
    slot = engine.lit(None, dtype=history.schema["ds"])
    features = plan.features(history, step + 1, slot)
    if partial:
        eligible = features.filter(engine.col("step") == step + 1)
        return history, eligible.drop("step", "ds").drop_nulls()
    return history, polars_state.issued(features, step + 1, rows["unique_id"])


@dataclasses.dataclass
class PolarsFitted:
    """Fixed-weight panel models with updatable Polars histories.

    Attributes:
        estimators: Models grouped by name and lead. Recursive and stacked
            models share the estimator at key 1 across all leads.
        feature_names: Ordered columns supplied to each estimator.
    """

    estimators: dict[str, dict[int, Any]]
    feature_names: tuple[str, ...]
    _plan: polars_state.Plan
    _state: polars_state.State
    _first: int
    _reserved: frozenset[str] = frozenset()
    _fitted: pl.DataFrame | None = None
    _keep_last_n: int | None = None
    _lengths: tuple[int, ...] = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Record initial tail lengths so truncated checkpoints fail closed."""
        self._keep_last_n = polars_retained.validate(
            self._plan, self._keep_last_n
        )
        self._state = polars_retained.limit(
            self._plan, self._state, self._keep_last_n
        )
        self._fitted = polars_retained.diagnostics(
            self._fitted, self._keep_last_n
        )
        # Keep the shared reservation set when splitting a large panel.
        series = self._state.features["unique_id"]
        if not self._reserved.issuperset(series):
            self._reserved = self._reserved.union(series)
        self._lengths = self._sizes(self._state.history)

    @staticmethod
    def _sizes(rows: pl.DataFrame) -> tuple[int, ...]:
        """Count observations in stable ID order."""
        return tuple(rows.group_by("unique_id").len().sort("unique_id")["len"])

    @property
    def keep_last_n(self) -> int | None:
        """Optional upper bound on retained target dates per series."""
        return self._keep_last_n

    def fitted_values(
        self,
        *,
        horizon: polars_horizon.Horizon = None,
        levels: abc.Sequence[float] | None = None,
    ) -> pl.DataFrame:
        """Return a copy of training predictions on the original target scale.

        Set fitted=True at fit time. Recursive models have one-step rows.
        Pass levels for Gaussian bands by series, model and lead.
        Use a rolling backtest for out-of-sample accuracy.
        """
        if self._fitted is None:
            raise ValueError("Use fitted=True to retain fitted values")
        rows = _polars_bands.select(self._fitted, self._plan, horizon)
        return _polars_bands.gaussian(rows, levels)

    def subset(self, ids: abc.Sequence[str | int] | pl.Series) -> PolarsFitted:
        """Reuse weights on selected IDs, preserving complete lag groups."""
        selected = self._state.subset(self._plan, ids)
        values = self._fitted
        if values is not None:
            values = values.join(
                selected.features.select("unique_id"),
                on="unique_id",
                how="semi",
                maintain_order="left",
            )
        return dataclasses.replace(
            self, _state=selected, _first=selected.instant, _fitted=values
        )

    def transfer(self, history: polars_input.Source) -> PolarsFitted:
        """Reuse weights on new IDs with full history and a valid origin."""
        target = self._state.transfer(self._plan, history, self._reserved)
        return dataclasses.replace(
            self, _state=target, _first=target.instant, _fitted=None
        )

    def replace_history(self, history: polars_input.Source) -> PolarsFitted:
        """Rebuild every current ID from corrected, published observations."""
        target = self._state.transfer(self._plan, history, None)
        return dataclasses.replace(self, _state=target, _first=target.instant)

    @property
    def differences(self) -> tuple[int, ...]:
        """Return the fixed or automatically selected sequence of lags."""
        return self._plan.targets.differences

    @property
    def frozen_scale(self) -> pl.DataFrame | None:
        """Return frozen centers, spreads and any fitted Box-Cox parameters."""
        if self._plan.freeze_scale:
            return self._state.inverse.stats.clone()
        return None

    def make_future_dataframe(
        self, *, horizon: polars_horizon.Horizon = None
    ) -> pl.DataFrame:
        """Return the exact keys needed for the requested prediction leads."""
        plan, state = polars_horizon.select(self._plan, self._state, horizon)
        return plan.required(state.grid).select(_KEYS)

    def get_missing_future(
        self,
        future: polars_input.Source,
        *,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Return missing future keys. Prediction also checks release times."""
        return polars_horizon.missing(
            self.make_future_dataframe(horizon=horizon), future, self._plan.freq
        )

    def predict(
        self,
        future: polars_input.Source | None = None,
        *,
        horizon: polars_horizon.Horizon = None,
        before_predict: polars_callbacks.Callback | None = None,
        after_predict: polars_callbacks.Callback | None = None,
    ) -> pl.DataFrame:
        """Predict selected leads using an optional new covariate plan.

        Args:
            future: CSV, Parquet or Polars data with one row per expected
                series and timestamp, selected covariates and known_at.
                Omit to use future rows supplied at fit time.
            horizon: Optional lead limit or explicit ordered leads. Recursive
                models may extend beyond the fitted horizon.
            before_predict: Function from a keyed Polars feature table to a
                table with the same columns and keys in the same order.
            after_predict: Function on a keyed prediction table in original
                units. A recursive model continues from the updated values.
                Direct and stacked models keep their other leads. Both hooks
                run per model and lead, including intermediate leads, with
                keys unique_id, ds, origin, horizon and model, in this call.

        Returns:
            A Polars table with series, target date, origin, horizon, model
            and prediction. Each call keeps the same fitted estimators.
        """
        engine = _library("polars")
        polars_callbacks.validate(before_predict, after_predict)
        plan, state = polars_horizon.select(self._plan, self._state, horizon)
        grid = state.inputs(plan, future)
        batches = grid.sort("horizon", "unique_id").partition_by("horizon")
        predictions = []
        strategy = plan.strategy
        for name, fitted in self.estimators.items():
            inverse = state.inverse if after_predict is not None else None
            path = polars_callbacks.Feedback(inverse, strategy == "recursive")
            history = state.normalized
            if history is None:
                history = state.history
            features = state.features
            for batch in batches:
                lead = batch["horizon"][0]
                rows = batch.join(features, on="unique_id").sort("unique_id")
                if plan.lags.partitions:
                    step = state.origin + (
                        lead - 1 if strategy == "recursive" else 0
                    )
                    rows = plan.lags.match(
                        history, rows, step, issue=state.instant
                    )
                rows = rows.with_columns(model=engine.lit(name))
                values = polars_callbacks.inputs(
                    before_predict, rows, self.feature_names
                )
                key = lead if strategy == "direct" else 1
                prediction = _arrays.numeric(
                    fitted[key].predict(values), (rows.height,), "prediction"
                )
                feedback = prediction
                if after_predict is not None:
                    prediction, feedback = path.apply(
                        after_predict, rows, prediction, lead
                    )
                rows = rows.with_columns(prediction=engine.Series(prediction))
                predictions.append(
                    rows.select(
                        *_KEYS, "origin", "horizon", "model", "prediction"
                    )
                )
                if strategy == "recursive" and lead < plan.horizon:
                    if after_predict is not None:
                        rows = rows.with_columns(
                            prediction=engine.Series(feedback)
                        )
                    origin = state.origin
                    history, features = _feedback(
                        plan, history, origin, origin + lead - 1, rows
                    )
        table = engine.concat(predictions).sort(_SORT)
        if after_predict is None and state.inverse is not None:
            table = state.inverse.restore(table)
        if len(plan.leads) < plan.horizon:
            table = table.filter(table["horizon"].is_in(plan.leads))
        return table

    def save(self, path: _types.Path, *, data_only: bool = False) -> None:
        """Save weights and retained observations with save_polars."""
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from falak_ml.forecast.polars_persistence import save_polars

        save_polars(self, path, data_only=data_only)

    @staticmethod
    @_remote.reads
    def load(
        path: _types.Path, *, trusted: bool = False, sha256: str | None = None
    ) -> PolarsFitted:
        """Load a saved predictor without refitting its estimators."""
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from falak_ml.forecast.polars_persistence import load_polars

        return load_polars(path, trusted=trusted)

    def checkpoint(self) -> pl.DataFrame:
        """Return observations required for resume, including full prefixes.

        This table includes original release times and historical targets
        even when publication is delayed. Protect it like the source data.
        """
        return self._state.history.select(self._plan.history)

    def update(self, new_data: polars_input.Source) -> PolarsFitted:
        """Advance all series in place without changing fitted estimators.

        Supply consecutive observations starting at the next timestamp.
        Include y, past, static and optional available_at. Any existing
        future covariate plan expires. Invalid updates leave state intact.
        """
        rows = self._read(new_data)
        if not rows["ds"].head(1).equals(self._state.grid["ds"].head(1)):
            raise ValueError(
                "Expected consecutive updates from the current origin"
            )
        combined = self.checkpoint().vstack(rows).sort(_KEYS)
        return self._restore(combined)

    def resume(self, history: polars_input.Source) -> PolarsFitted:
        """Restore lag state from checkpoint data for the same fitted model.

        Supply an unmodified checkpoint or a Parquet file made from one.
        This replaces history in place. It cannot change the ID set,
        static inputs or fitted estimators, or predate the training origin.
        """
        rows = self._read(history, checkpoint=True)
        return self._restore(rows, checkpoint=True)

    def _read(
        self, source: polars_input.Source, *, checkpoint: bool = False
    ) -> pl.DataFrame:
        """Validate an independent update batch or checkpoint."""
        fields = dataclasses.replace(
            self._plan.fields, known=self._plan.lags.partitions
        )
        rows = polars_input.read(
            source, fields, self._plan.freq, checkpoint=checkpoint
        ).select(self._plan.history)
        ids = rows["unique_id"].unique().sort()
        if not ids.equals(self._state.features["unique_id"].sort()):
            raise ValueError("Expected data for every fitted ID")
        if rows["y"].null_count() or (
            not checkpoint and rows["ds"].n_unique() * len(ids) != rows.height
        ):
            raise ValueError(
                "Expected complete observations for every fitted ID"
            )
        return rows

    def _check_calendar(
        self, panel: polars_input.Panel, rows: pl.DataFrame, *, checkpoint: bool
    ) -> None:
        """Check the origin and retained tail against the fitted calendar."""
        engine = _library("polars")
        plan = self._plan
        ticks = panel.dates.cast(engine.Int64)
        instant = ticks[panel.count]
        elapsed = _polars_calendar.elapsed(
            self._first, instant, plan.freq, ticks[1] - ticks[0]
        )
        if elapsed is None or elapsed < 0:
            raise ValueError(
                "Checkpoint must be on the original forecast calendar"
            )
        width = polars_retained.width(plan, self._keep_last_n)
        expected = tuple(
            size + elapsed if width is None else min(width, size + elapsed)
            for size in self._lengths
        )
        if checkpoint and self._sizes(rows) != expected:
            raise ValueError("Checkpoint must contain the full history tail")

    def _restore(
        self, rows: pl.DataFrame, *, checkpoint: bool = False
    ) -> PolarsFitted:
        """Recompute availability from exact timestamps before committing."""
        plan = self._plan
        panel = polars_input.align(rows, plan.freq, plan.horizon)
        self._check_calendar(panel, rows, checkpoint=checkpoint)
        candidate = polars_state.state(
            plan, panel, panel.count, stats=self.frozen_scale
        )
        if plan.fields.groups:
            keys = ["unique_id", *plan.fields.groups]
            current = (
                self._state.history.select(keys).unique().sort("unique_id")
            )
            if not rows.select(keys).unique().sort("unique_id").equals(current):
                raise ValueError("Group membership cannot change")
        if plan.fields.static:
            keys = ["unique_id", *plan.fields.static]
            observed = rows.select(keys).unique().sort("unique_id")
            expected = self._state.features.select(keys).sort("unique_id")
            if not observed.equals(expected):
                raise ValueError("Static features cannot change")
        self._state = polars_retained.limit(plan, candidate, self._keep_last_n)
        return self
