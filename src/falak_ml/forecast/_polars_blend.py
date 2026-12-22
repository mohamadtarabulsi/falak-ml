# SPDX-License-Identifier: SUL-1.0
"""Learn and deploy ensemble weights on native Polars forecast panels."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import (
    _blends_grid,
    _objective,
    _polars_blend_cal,
    _polars_categories_blend,
    _polars_ensemble,
    _polars_loss,
    _validation,
    automatic,
    polars_partial,
    polars_scores,
)
from falak_ml.forecast._polars_categories import Schema
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_fitted import PolarsFitted

if TYPE_CHECKING:
    import polars as pl


@dataclasses.dataclass(frozen=True, eq=False)
class PolarsBlend:
    """Rolling ensemble estimates with reusable final weights.

    Attributes:
        backtest: One blend per historical prediction, optionally with bands.
        future: Blends at the deployment origin.
        weights: Per-origin selections, eligible counts and cold starts.
        leaderboard: Point scores for all candidates and the ensemble.
    """

    backtest: pl.DataFrame
    future: pl.DataFrame
    weights: pl.DataFrame
    leaderboard: pl.DataFrame
    _weights: _polars_ensemble.FrozenWeights = dataclasses.field(repr=False)
    _base: PolarsFitted = dataclasses.field(repr=False)
    _calibration: _polars_blend_cal.Calibration | None = dataclasses.field(
        repr=False
    )
    _schema: Schema | None = dataclasses.field(default=None, repr=False)

    def deploy(
        self,
    ) -> (
        _polars_ensemble.PolarsEnsemble
        | _polars_categories_blend.CategoricalEnsemble
    ):
        """Freeze models, weights and any calibration scores for prediction.

        Runs with categorical fields also freeze the final vocabulary.
        """
        ensemble = _polars_ensemble.PolarsEnsemble(
            polars_partial.IncrementalPolars(self._base),
            self._weights,
            self._calibration,
        )
        if self._schema is None:
            return ensemble
        return _polars_categories_blend.CategoricalEnsemble(
            ensemble, self._schema
        )

    def apply(self, future: pl.DataFrame) -> pl.DataFrame:
        """Combine new model predictions using the final frozen weights.

        Pass a single forecast origin from PolarsFitted.predict at or after
        the original deployment cutoff. Returns point predictions only.
        """
        return self._weights.apply(future)


@dataclasses.dataclass(frozen=True, eq=False)
class _Policy:
    """Settings for one expanding weight selection problem."""

    objective: _objective.PredictorObjective
    size: int
    minimum: int

    def select(self, history, eligible):
        """Use uniform weights while there are too few scorable targets."""
        rows = history.rows[eligible]
        actual = rows["y"].to_numpy()
        if len(rows) < self.minimum or (
            self.objective.metric == "wape" and not actual.any()
        ):
            return np.ones(history.points.shape[1], dtype=int), True
        reference = (
            rows["reference"].to_numpy()
            if self.objective.track
            else np.zeros_like(actual)
        )
        weights = None
        if self.objective.horizon_weight is not None:
            weights = np.asarray(self.objective.horizon_weight)[
                rows["horizon"].to_numpy() - 1
            ]
        groups = _polars_loss.positions(rows, weights)
        return (
            automatic.select_weights(
                history.points[eligible],
                actual,
                reference,
                self.size,
                self.objective,
                groups,
            ),
            False,
        )

    def walk(self, history, indices, cutoff):
        """Advance strictly through releases, reusing unchanged estimates."""
        rows = history.rows[indices]
        valid = rows["y"].is_not_null().to_numpy()
        if self.objective.horizon_weight is not None:
            positive = np.asarray(self.objective.horizon_weight) > 0
            valid = valid & positive[rows["horizon"].to_numpy() - 1]
        observed = indices[valid]
        arrivals = rows["available_at"].to_physical().to_numpy()[valid]
        order = np.argsort(arrivals, kind="stable")
        released = arrivals[order]
        observed = observed[order]
        origins, offsets = np.unique(
            rows["origin"].to_physical().to_numpy(), return_index=True
        )
        state = None
        for origin, block in zip(
            [*origins, cutoff], [*np.split(indices, offsets[1:]), None]
        ):
            count = int(np.searchsorted(released, origin, side="left"))
            if state is None or count != state[0]:
                state = count, *self.select(history, observed[:count])
            yield int(origin), block, *state


def _weights(records, by, rows):
    """Keep integer identifiers and nanosecond origin timestamps lossless."""
    engine = _library("polars")
    schema = {key: rows.schema[key] for key in by}
    return engine.DataFrame(records, schema_overrides=schema).with_columns(
        engine.col("origin").cast(rows.schema["origin"])
    )


def fit(
    backtest,
    future,
    fitted,
    objective,
    by,
    ensemble_size,
    min_samples,
    coverage,
    window,
    asymmetric,
    schema=None,
):
    """Learn rolling weights and freeze the deployment estimates."""
    engine = _library("polars")
    names = tuple(fitted.estimators)
    by = _blends_grid.labels(by, "by")
    if not set(by).issubset({"unique_id", "horizon"}):
        raise ValueError("by may contain only unique_id and horizon")
    if len(names) < 2 or "blend" in names:
        raise ValueError("Use two or more models with names other than blend")
    policy = _Policy(
        objective,
        _validation.positive(ensemble_size, "ensemble_size"),
        _validation.positive(min_samples, "min_samples"),
    )
    history = _polars_ensemble.align(backtest, names)
    live = _polars_ensemble.align(future, names)
    cutoff = live.rows["origin"].to_physical()[0]
    forecasts = np.empty(len(history.rows))
    records = []
    final = {}
    for key, indices in history.groups(by):
        for origin, block, count, counts, cold in policy.walk(
            history, indices, cutoff
        ):
            if block is None:
                final[key] = counts
            else:
                forecasts[block] = _polars_ensemble.active_average(
                    history.points[block], counts
                )
            for name, weight in zip(names, counts / counts.sum()):
                records.append(
                    dict(
                        zip(by, key),
                        origin=origin,
                        model=name,
                        weight=float(weight),
                        n_train=count,
                        cold_start=cold,
                    )
                )
    estimates = np.empty(len(live.rows))
    for key, block in live.groups(by):
        estimates[block] = _polars_ensemble.active_average(
            live.points[block], final[key]
        )
    past = history.forecast(forecasts)
    ahead = live.forecast(estimates)
    candidates = backtest.select(past.columns)
    if "level" in backtest.columns:
        candidates = candidates.unique(maintain_order=True)
    panel = engine.concat([candidates, past])
    board = (
        _polars_loss.leaderboard(panel, objective, (*names, "blend"))
        if "reference" in panel.columns
        else polars_scores.scores(panel)
    )
    calibration = None
    if coverage is not None:
        calibration = _polars_blend_cal.freeze(
            past, fitted, coverage, window, asymmetric
        )
        past, ahead = polars_scores.intervals(
            past, ahead, coverage, window, asymmetric
        )
    return PolarsBlend(
        past,
        ahead,
        _weights(records, by, live.rows),
        board,
        _polars_ensemble.FrozenWeights(
            by, names, final, cutoff, live.rows.schema["origin"]
        ),
        dataclasses.replace(fitted, _fitted=None),
        calibration,
        schema,
    )
