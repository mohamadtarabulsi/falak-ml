# SPDX-License-Identifier: SUL-1.0
"""Chooses a shared boosting iteration by rolling forecast performance."""

# Use the same regression windows and inference grid as rolling backtests.
# pylint: disable=protected-access

from collections import abc
import dataclasses
from typing import Any

import pandas as pd

from falak_ml.forecast import _boosting_categories as categories
from falak_ml.forecast import _boosting_engines as engines
from falak_ml.forecast import _boosting_rounds as stages
from falak_ml.forecast import _boosting_score
from falak_ml.forecast import _boosting_stages
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _objective
from falak_ml.forecast import _output
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_window as window
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import _shared
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import regression_cv
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.fitted import FittedRegression, PreparedRegression
from falak_ml.forecast.regression import _Regression, regression

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True, eq=False)
class BoostingCV:
    """Holds a refit and the evidence used to choose its boosting budget.

    Attributes:
        fitted: Regression refit through the final released training period.
        best_iteration: Selected one-based round used in the refit.
        history: Mean validation scores for every evaluation.
        folds: Per-round forecast errors and sample sizes by issue date.
        stage_predictions: Held-out predictions with iteration if requested.
        validation_predictions: Scored forecasts from the selected round.
        origin: First requested forecast date after the supplied targets.
        bridge: Extra leads forecast internally to span publication delays.
        by_horizon: Selected round's scores by issue and positive-weight lead.
    """

    fitted: FittedRegression
    best_iteration: int
    history: pd.DataFrame
    folds: pd.DataFrame
    validation_predictions: pd.DataFrame
    origin: pd.Timestamp
    bridge: int
    by_horizon: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)
    stage_predictions: pd.DataFrame | None = None

    def predict(self, *, future: DataSource | None = None) -> pd.DataFrame:
        """Forecasts the selected horizon, omitting any publication bridge.

        Args:
            future: Known features keyed by ID and date through the horizon,
                including bridge dates. Each known_at must precede origin.

        Returns:
            Point forecasts with one-based leads from the final issue.
        """
        leads, dates = self.fitted._grid(None)
        grid = self.fitted._keys(dates)
        schema = self.fitted._schema
        if future is not None:
            grid = schema.future(future, grid, self.origin, leads)
        elif schema.known:
            raise ValueError("Expected future rows with known features")
        output = self.fitted._predict_frame(grid, leads, dates)
        result = output.loc[output["ds"] >= self.origin].reset_index(drop=True)
        result["origin"] = self.origin
        result["horizon"] -= self.bridge
        result["bridge"] = self.bridge
        return result


@dataclasses.dataclass(frozen=True, eq=False)
class _Fold:
    """Keeps the forecasting context fixed while its trees grow."""

    fitted: FittedRegression
    grid: pd.DataFrame
    scored: pd.DataFrame

    def advance(self, iteration: int) -> None:
        """Advance each estimator by one tree."""
        stages.advance(self.fitted, iteration)

    def evaluate(
        self, iteration: int, plan: _boosting_stages.Policy
    ) -> tuple[dict, pd.DataFrame]:
        """Regenerate forecasts, including recursive feedback and bridges."""
        leads, dates = self.fitted._grid(None)
        output = self.fitted._predict_frame(self.grid, leads, dates)
        rows = self.scored.assign(
            prediction=output.loc[self.scored.index, "prediction"]
        )
        first = rows.iloc[0]
        summary = {
            "iteration": iteration,
            "origin": first["origin"],
            "train_end": first["train_end"],
            "bridge": first["bridge"],
            "training_rows": sum(self.fitted.training_rows),
            "validation_rows": len(rows),
            **_boosting_score.measure(rows, plan.objective, plan.custom),
        }
        return summary, rows


@dataclasses.dataclass(frozen=True, eq=False)
class _Experiment:
    """Constructs consistent released training data for validation and refit."""

    data: panel.Panel
    raw: pd.DataFrame
    inputs: regression_cv._Inputs
    roles: window.Roles
    model: _Regression
    max_history: int | None
    objective: _objective.Objective

    def prepare(
        self, history: pd.DataFrame, grid: pd.DataFrame, origin: pd.Timestamp
    ) -> PreparedRegression:
        """Fits scaling, lags and categorical levels from available rows."""
        schema = self.roles.attach(
            history, self.inputs.source, self.data.freq, self.data.known, ()
        )
        return window.prepare(
            self.model,
            None,
            self.inputs.training(history, origin),
            grid,
            schema,
            self.inputs.leads(grid["ds"].nunique()),
            self.inputs.sample_weight,
        )

    def fold(self, origin: pd.Timestamp, options: engines.Settings) -> _Fold:
        """Builds a forecast window and retains indices into its full grid."""
        history, grid = self.data.window(
            origin,
            self.inputs.horizon,
            max_history=self.max_history,
            include_releases=True,
        )
        scored = _output.annotate(
            grid[_KEYS], history, origin, self.inputs.horizon
        )
        targets = self.raw.loc[pd.MultiIndex.from_frame(scored[_KEYS])]
        scored["actual"] = targets["y"].to_numpy()
        scored["available_at"] = targets["available_at"].to_numpy()
        scored["model"] = options.engine
        if (scored["available_at"] >= self.data.next_date).any():
            raise ValueError("Validation targets must be released before refit")
        if self.inputs.sample_weight is not None:
            key = self.inputs.sample_weight
            weights = _sample_weights.align(
                self.inputs._slice(scored, training=True), scored[_KEYS], key
            )
            scored["sample_weight"] = weights[key].to_numpy()
            scored = scored.loc[scored["sample_weight"] > 0]
            if scored.empty:
                raise ValueError("Expected positive validation weight per fold")
        scored = _lead_weights.supported(scored, self.objective.horizon_weight)
        prepared = self.prepare(history, grid, origin)
        return _Fold(stages.initialize(prepared, options), grid, scored)

    def final_window(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Defers known future inputs to predict() while validating history."""
        issue = self.data.next_date
        history, grid = dataclasses.replace(self.data, known=()).window(
            issue,
            self.inputs.horizon,
            max_history=self.max_history,
            include_releases=True,
        )
        if self.data.known:
            matched = self.raw.loc[pd.MultiIndex.from_frame(history[_KEYS])]
            if (matched["known_at"] >= issue).any():
                raise ValueError("known_at must be strictly before origin")
            names = list(self.data.known)
            history[names] = matched[names].to_numpy()
            history.attrs["forecast_known_at"] = _shared.Shared(
                matched["known_at"]
            )
        return history, grid


def _search(
    folds: list[_Fold], options: engines.Settings, plan: _boosting_stages.Policy
):
    """Combine out-of-fold evidence and discard fold learners before refit."""
    selected, history, details, predictions, retained = _boosting_stages.search(
        folds, options, plan
    )
    return (
        selected,
        pd.DataFrame(history),
        pd.DataFrame(details),
        pd.concat(predictions, ignore_index=True),
        (
            pd.concat(
                [frame.assign(iteration=i) for i, frame in retained],
                ignore_index=True,
            )
            if retained
            else None
        ),
    )


def fit_boosted_cv(
    data: DataSource,
    engine: str = "lightgbm",
    *,
    windows: int,
    horizon: int = 1,
    step: int | None = None,
    model: _Regression | None = None,
    rounds: int = 100,
    patience: int = 10,
    depth: int = 6,
    learning_rate: float = 0.05,
    seed: int = 0,
    params: abc.Mapping[str, Any] | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    categorical_known: abc.Sequence[str] = (),
    categorical_past: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    metric: _boosting_stages.Metric = "mae",
    series_metric: _boosting_stages.SeriesMetric | None = None,
    direction: bool = False,
    direction_penalty: float | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    fold_weight: abc.Sequence[float] | None = None,
    eval_every: int = 1,
    min_delta: float = 0.0,
    on_round: _boosting_stages.Callback | None = None,
    keep_predictions: bool = False,
    max_history: int | None = None,
) -> BoostingCV:
    """Selects a common round across rolling windows and refits from scratch.

    Each issue uses the common history published strictly before that date.
    Windows end within the prefix published before the final issue, the first
    period after the last supplied label. A round's score averages losses
    with equal window weights by default. Reserve fresh data for final testing.

    Args:
        data: Aligned regular panel with ds, y, optional unique_id and
            available_at. A release delay inserts internal bridge forecasts.
        engine: Separately installed lightgbm, xgboost or catboost.
        windows: Number of historical forecast issues to evaluate.
        horizon: Scored periods starting at each issue, including the refit.
        step: Distance between issues. Defaults to horizon.
        model: Regression or lag_regression design. The engine replaces its
            estimator. Defaults to unscaled recursive regression features.
        rounds: Maximum boosting rounds per learner. CatBoost trains this
            many trees per fold up front, then evaluates prefixes. Patience
            and callbacks stop evaluation. The final refit only trains the
            selected number of trees.
        patience: Number of consecutive evaluations without improvement.
        depth: Maximum tree depth in [1, 12].
        learning_rate: Shrinkage factor in (0, 1].
        seed: Nonnegative integer below 2**31.
        params: More training parameters by the names of the engine, such as
            {"num_leaves": 63, "min_data_in_leaf": 20}. They replace the
            defaults of Falak ML, depth and learning_rate included.
        freq: Shared pandas frequency.
        known: Numeric features with known_at strictly before each issue.
        static: Constant numeric columns per ID.
        categorical: Constant string or integer labels per ID.
        categorical_known: Target-date labels released via known_at.
        categorical_past: Labels observed with the most recent target.
        past: Numeric observations released with y. For multiple leads
            including bridges, use a direct or stacked design.
        sample_weight: Nonnegative training and validation weight column.
            Zero-weight rows remain available to build lags.
        metric: MAE, sMAPE, balanced, Ranking or a callable accepting
            (actual, prediction, weight) and returning a finite loss.
        series_metric: Minimize 'rmse', 'mape' or a series-aware callback
            receiving actual, prediction, ID and date vectors, plus optional
            weight_series. Leave metric and direction options at defaults.
        fold_weight: Relative importance by validation window, oldest first.
        eval_every: Check scores at this interval and at the final round.
        min_delta: Minimum absolute loss reduction to replace the best score.
        on_round: Receive each evaluation dict. Return False to stop.
        keep_predictions: Retain forecasts at every evaluated round.
        direction: Prioritize miss rate, breaking ties with MAE or sMAPE.
        direction_penalty: Cost added per miss to MAE or sMAPE. Incompatible
            with direction=True. Balanced rankings already include direction.
        horizon_weight: Nonnegative validation weights for leads 1 to horizon.
            Multiply these by sample weights within each window. Exclude
            zero-weight leads from scoring but still forecast them.
        max_history: Maximum released periods used per fit and series.

    Returns:
        A refit, selection history, per-fold losses and validation forecasts.

    Raises:
        ImportError: If the requested engine is unavailable.
        TypeError: For an unsupported model.
        ValueError: For invalid settings, missing releases or unusable folds.
    """
    options = engines.Settings(
        engine, rounds, patience, depth, learning_rate, seed, params=params
    )
    horizon = _validation.positive(horizon, "horizon")
    windows = _validation.positive(windows, "windows")
    plan = _boosting_stages.policy(
        windows=windows,
        fold_weight=fold_weight,
        eval_every=eval_every,
        min_delta=min_delta,
        on_round=on_round,
        keep_predictions=keep_predictions,
        metric=metric,
        series_metric=series_metric,
        direction=direction,
        direction_penalty=direction_penalty,
        horizon_weight=_lead_weights.validate(horizon_weight, horizon),
    )
    if model is None:
        model = regression(scale=False, strategy="recursive")
    if not isinstance(model, _Regression):
        raise TypeError("Expected a regression or lag_regression specification")
    source = read_data(data).reset_index(drop=True)
    codec, source, known, past = categories.prepare(
        source, known, past, categorical_known, categorical_past, sample_weight
    )
    options = dataclasses.replace(options, codec=codec)
    dataset = panel.prepare(source, freq=freq, known=known)
    inputs = regression_cv._Inputs(
        regression_cv._indexed_inputs(source),
        dataset.known,
        (),
        sample_weight,
        horizon,
    )
    roles = window.Roles(
        _ragged.names(static), _ragged.names(past), _ragged.names(categorical)
    )
    run = _Experiment(
        dataset,
        dataset.frame.set_index(_KEYS),
        inputs,
        roles,
        model,
        max_history,
        plan.objective,
    )
    history, grid = run.final_window()
    visible = dataset.dates[dataset.dates <= history["ds"].max()]
    origins = _output.schedule(
        dataclasses.replace(dataset, dates=visible),
        horizon,
        windows,
        step,
        False,
    )
    selected, scores, folds, predictions, retained = _search(
        [run.fold(origin, options) for origin in origins], options, plan
    )
    final = run.prepare(history, grid, dataset.next_date)
    return BoostingCV(
        stages.refit(final, options, selected),
        selected,
        scores,
        folds,
        predictions,
        dataset.next_date,
        grid["ds"].nunique() - horizon,
        _boosting_score.by_horizon(predictions, plan.objective, plan.custom),
        retained,
    )
