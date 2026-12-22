# SPDX-License-Identifier: SUL-1.0
"""Automatic forecast combinations with a chronological selection boundary."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _balanced
from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _objective
from falak_ml.forecast import _output
from falak_ml.forecast._types import Forecaster, Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import catalog
from falak_ml.forecast import panel
from falak_ml.forecast.data import DataSource
from falak_ml.forecast import runner

_Models = Forecasters


@dataclasses.dataclass(frozen=True, eq=False)
class AutoForecast:
    """A selected forecast and its performance after selection.

    Attributes:
        failures: Diagnostics for candidates skipped during validation.
        search: Candidate counts and timing when a search budget was supplied.
        validation: Scores used to build the blend, including its components.
        weights: Nonzero weights by candidate, fixed at the cutoff.
        cutoff: First holdout origin, exclusive for selection labels.
        holdout: Score of the frozen combination on subsequent origins.
        backtest: Individual predictions made in the holdout.
        future: Forecasts from the latest available history.
        model: Callable for predict() on subsequent origins with the same
            schema, frequency and training history policy.
    """

    validation: pd.DataFrame
    weights: dict[str, float]
    cutoff: pd.Timestamp
    holdout: pd.DataFrame
    backtest: pd.DataFrame
    future: pd.DataFrame
    model: Forecaster
    search: _budget.SearchReport | None = None
    failures: pd.DataFrame = dataclasses.field(
        default_factory=lambda: errors.report(None)
    )


def _presets(preset: str, season: int, direction: bool) -> dict:
    """Builds a deterministic lineup. Only comprehensive needs PyTorch."""
    if preset not in ("fast", "balanced", "comprehensive"):
        raise ValueError("preset must be fast, balanced or comprehensive")
    candidates = {
        "naive": catalog.model("naive"),
        "seasonal": catalog.model("seasonal", period=season),
        "ridge": catalog.model("ridge"),
        "ridge_direct": catalog.model("ridge", strategy="direct"),
    }
    if direction:
        candidates["direction"] = catalog.model("direction")
    if preset != "fast":
        candidates.update(
            {
                name: catalog.model(name)
                for name in ("forest", "hist_boosting", "boosting", "theta")
            }
        )
        candidates["npts"] = catalog.model("npts", period=season)
    if preset == "comprehensive":
        for name in ("auto_arima", "auto_ets", "dlinear", "gru", "patchtst"):
            candidates[name] = catalog.model(name)
    return candidates


def weighted_average(matrix: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Computes a convex combination, preserving equal and flat predictions."""
    if len(counts) == 1:
        return matrix[:, 0]
    with np.errstate(over="raise", invalid="raise"):
        try:
            mean = (matrix * counts).sum(axis=1) / counts.sum()
        except FloatingPointError:
            scale = np.maximum(np.abs(matrix).max(axis=1), 1.0)
            unit = matrix / scale[:, None]
            mean = scale * np.clip(
                (unit * counts).sum(axis=1) / counts.sum(), -1, 1
            )
    return np.clip(mean, matrix.min(axis=1), matrix.max(axis=1))


def select_weights(
    matrix: np.ndarray,
    actual: np.ndarray,
    reference: np.ndarray,
    size: int,
    objective: _objective.Objective,
    groups: _balanced.Groups | None = None,
) -> np.ndarray:
    """Adds one member per round, allowing repeats. Keeps the best prefix."""
    counts = np.zeros(matrix.shape[1], dtype=int)
    best = None
    selected = counts.copy()

    def loss(trial: np.ndarray) -> tuple[float, float]:
        active = trial > 0
        point = weighted_average(matrix[:, active], trial[active])
        return objective.loss(point, actual, reference, groups)

    choices = np.eye(len(counts), dtype=int)
    for _ in range(size):
        trials = choices + counts
        losses = [loss(trial) for trial in trials]
        index = min(range(len(losses)), key=losses.__getitem__)
        counts = trials[index]
        if best is None or losses[index] < best:
            best = losses[index]
            selected = counts.copy()
            if best == (0, 0.0):
                break
    return selected


def _blend(
    components: _Models, counts: np.ndarray, cutoff: pd.Timestamp
) -> Forecaster:
    """Locks in the candidate order and prevents retrospective reuse."""

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        if future.attrs.get("forecast_origin", future["ds"].min()) < cutoff:
            raise ValueError(
                "Selected ensemble cannot forecast before its cutoff"
            )
        grid = future[["unique_id", "ds"]].copy()
        matrix = np.column_stack(
            [
                _output.aligned(
                    grid, model(history.copy(), future.copy(), freq=freq)
                )
                for model in components.values()
            ]
        )
        grid["prediction"] = weighted_average(matrix, counts)
        return grid

    return forecast


def auto_forecast(
    data: DataSource,
    models: _Models | None = None,
    *,
    horizon: int,
    windows: int,
    holdout: int,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    max_history: int | None = None,
    preset: str = "fast",
    season: int = 7,
    ensemble_size: int = 32,
    direction: bool = False,
    metric: _objective.Metric = "mae",
    direction_penalty: float | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    time_limit: float | None = None,
    patience: int | None = None,
    on_error: str = "raise",
    level: float | None = 0.9,
    calibration_window: int | None = None,
) -> AutoForecast:
    """Selects a weighted ensemble, tests it once and forecasts the next block.

    Only forecasts whose outcomes were released before the first holdout
    origin can affect the weights. Active candidates refit at every origin.

    Args:
        data: Regular panel or data path accepted by prepare.
        models: Optional named candidates, replacing the preset.
        horizon: Forecast length in periods.
        windows: Number of validation origins before the holdout.
        holdout: Number of later origins reserved for evaluation.
        step: Distance between origins. Defaults to horizon.
        freq: Pandas calendar frequency.
        known: Covariates with known_at timestamps.
        time_limit: Soft search limit in seconds, checked after each candidate.
        on_error: Use "skip" to exclude candidates failing during validation.
        patience: Stop after this many consecutive candidates without a
            strict validation improvement. Ties count as no improvement.
        max_history: Optional limit on released periods per series.
        preset: Fast, balanced or comprehensive, in lowercase.
        season: Seasonal period for preset benchmarks.
        ensemble_size: Maximum greedy additions, with replacement. Set to
            one to choose a single candidate. Ties favor earlier candidates.
        metric: Minimize "mae", "smape" in percentage points or "balanced"
            across five components. Pass Ranking for custom weights.
        horizon_weight: Nonnegative importance by lead, starting at 1.
        direction_penalty: Add this cost in metric units per wrong direction.
            Mutually exclusive with direction=True.
        direction: Minimize directional misses first, then the metric.
        level: Interval level calibrated on earlier released holdout errors,
            or None to disable intervals.
        calibration_window: Maximum historical errors per calibration group.

    Returns:
        Validation and held-out scores, the selected weights, historical
        predictions, next forecast and a reusable forecaster.
    """
    horizon = _validation.positive(horizon, "horizon")
    objective = _objective.Objective(
        direction,
        metric,
        direction_penalty,
        _lead_weights.validate(horizon_weight, horizon),
    )
    failures = errors.policy(on_error)
    budget = _budget.Budget(time_limit, patience, objective.keys)
    windows = _validation.positive(windows, "windows")
    holdout = _validation.positive(holdout, "holdout")
    step = horizon if step is None else _validation.positive(step, "step")
    season = _validation.positive(season, "season")
    size = _validation.positive(ensemble_size, "ensemble_size")
    if models is None:
        candidates = _presets(preset, season, objective.track)
    else:
        if preset != "fast":
            raise ValueError("Use either a preset or custom models")
        candidates = _output.lineup(models)
    if "blend" in candidates:
        raise ValueError("blend is reserved for the selected combination")
    prepared = panel.prepare(data, freq=freq, known=known)
    config = dict(
        horizon=horizon,
        step=step,
        max_history=max_history,
        ensemble=False,
        select=False,
        direction=direction,
    )

    def validate(lineup):
        past, _ = runner.evaluate(
            prepared,
            _budget.validation_models(lineup, failures),
            windows=windows,
            skip=holdout,
            live=False,
            level=None,
            calibration_window=None,
            **config,
        )
        cutoff = prepared.dates[-(horizon + (holdout - 1) * step)]
        eligible = past[past["available_at"] < cutoff]
        if eligible.empty:
            raise ValueError("No validation labels released before the holdout")
        return eligible

    eligible = budget.evaluate(
        candidates, validate, objective.leaderboard, failures=failures
    )
    cutoff = prepared.dates[-(horizon + (holdout - 1) * step)]
    if budget.report is not None or failures:
        names = set(eligible["model"])
        candidates = {
            name: model for name, model in candidates.items() if name in names
        }
    eligible = _lead_weights.supported(eligible, objective.horizon_weight)
    frames = [eligible[eligible["model"] == name] for name in candidates]
    matrix = np.column_stack(
        [frame["prediction"].to_numpy() for frame in frames]
    )
    base = frames[0].copy()
    counts = select_weights(
        matrix,
        base["actual"].to_numpy(),
        base["reference"].to_numpy(),
        size,
        objective,
        (
            _balanced.Groups.from_rows(base, objective.horizon_weight)
            if objective.balanced or objective.horizon_weight is not None
            else None
        ),
    )
    active = counts > 0
    weights = {
        name: float(count / counts.sum())
        for name, count in zip(candidates, counts)
        if count
    }
    base["model"] = "blend"
    base["prediction"] = weighted_average(matrix[:, active], counts[active])
    validation = objective.leaderboard(
        pd.concat([eligible, base], ignore_index=True)
    )
    blend = _blend(
        {name: candidates[name] for name in weights}, counts[active], cutoff
    )
    predictions, future = runner.evaluate(
        prepared,
        {"blend": blend},
        windows=holdout,
        live=True,
        level=level,
        calibration_window=calibration_window,
        **config,
    )
    return AutoForecast(
        validation,
        weights,
        cutoff,
        objective.leaderboard(predictions),
        predictions,
        future,
        blend,
        budget.report,
        errors.report(failures),
    )
