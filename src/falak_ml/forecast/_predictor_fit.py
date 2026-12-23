# SPDX-License-Identifier: SUL-1.0
"""Compare model families on identical released windows before refitting."""

import contextlib
import dataclasses
import functools
import time
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _choice
from falak_ml.forecast import _ended
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_cells
from falak_ml.forecast import _last_fits
from falak_ml.forecast import _lineup_rows
from falak_ml.forecast import _objective
from falak_ml.forecast import _predictor_members
from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _preferred
from falak_ml.forecast import _progress
from falak_ml.forecast import _predictor_stages as layers
from falak_ml.forecast import _ragged
from falak_ml.forecast import _refit_schedule
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast import _target_choice
from falak_ml.forecast import _timed_search
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast import _validation_runs
from falak_ml.forecast import automatic
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast._predictor_local import LocalMember, needs_panel
from falak_ml.forecast._predictor_neural import NeuralMember
from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.regression import _Regression

Recipe = _Regression | _Neural | Forecaster
Member = FittedRegression | NeuralMember | LocalMember


@dataclasses.dataclass(frozen=True)
class Config:
    """Immutable feature roles and decision rule shared by all members."""

    horizon: int
    freq: str
    known: tuple[str, ...]
    static: tuple[str, ...]
    categorical: tuple[str, ...]
    past: tuple[str, ...]
    objective: _objective.Objective
    sample_weight: str | None = None
    known_by_horizon: horizon_features.Plan = ()
    max_gap: int = 0
    start: int | None = None
    min_history: int = 0
    keep_ended: bool = False
    missing_inputs: tuple[str, ...] = ()

    def features(self) -> dict[str, Any]:
        """Returns input declarations accepted by the backtest and final fit."""
        return {
            "freq": self.freq,
            "known": self.known,
            "static": self.static,
            "categorical": self.categorical,
            "past": self.past,
            "sample_weight": self.sample_weight,
            "known_by_horizon": dict(self.known_by_horizon),
        }

    def worded(self, data: DataSource) -> tuple["Config", DataSource]:
        """Loads the data and names one input per word of its text columns."""
        if not self.known + self.static + self.past:
            return self, data
        source = read_data(data)
        _input_cells.apart(self.categorical, self.known + self.past)
        names = {
            role: _input_cells.expand(source, getattr(self, role))
            for role in ("known", "static", "past", "missing_inputs")
        }
        choices = _input_cells.by_lead(source, dict(self.known_by_horizon))
        config = dataclasses.replace(
            self, known_by_horizon=tuple(choices.items()), **names
        )
        return config, source

    def checked(self, data, *, weighted=True):
        """Completes short gaps, then returns valid rows and their schema."""
        if self.max_gap:
            data = _short_gaps.complete(data, self)
        frame, schema = _ragged.checked_history(
            data,
            self.freq,
            self.known,
            self.static,
            self.categorical,
            self.past,
            sample_weight=self.sample_weight if weighted else None,
        )
        frame = frame.drop(columns=["origin", "n_train", "released_at"])
        if self.max_gap:
            frame[_short_gaps.FILLED] = data[_short_gaps.FILLED]
        return frame, schema

    def normalize(self, data) -> pd.DataFrame:
        """Preserves category labels and fills implicit publication times."""
        frame, schema = self.checked(data)
        # A live, shared forecast origin also requires a common final date.
        schema.history(frame)
        return frame

    def scaled(self, history) -> "Config":
        """Fixes the seasonal scales used by some metrics to this history."""
        objective = self.objective.fitted(history, self.freq)
        return dataclasses.replace(self, objective=objective)

    def defaults(self, **options) -> dict[str, _Regression]:
        """Contrasts linear and nonlinear forecasts under the same inputs."""
        strategy = (
            "stacked" if self.past or self.known_by_horizon else "recursive"
        )
        return _lineup_rows.default(strategy, **options)

    def refit(
        self, history, recipes, *, ended=None, timings=None
    ) -> dict[str, Member]:
        """Fits every candidate on the full history at the new cutoff.

        Ended series add training rows, but no member forecasts them.
        """
        training = history
        if ended is not None:
            training = _short_series.join(history, ended)
        members = {}
        for name, model in _progress.each(recipes, "refit_seconds"):
            start = time.perf_counter()
            fit = errors.named(name, _predictor_members.fit, "final fit")
            members[name] = fit(self, model, history, training)
            if timings is not None:
                timings[name]["refit_seconds"] = time.perf_counter() - start
        return members


@dataclasses.dataclass(frozen=True)
class Fit:
    """One committed predictor state. Updates replace the state atomically."""

    history: pd.DataFrame
    recipes: dict[str, Recipe]
    members: dict[str, Member]
    validation: pd.DataFrame
    counts: dict[str, int]
    report: _budget.SearchReport | None
    calibration: pd.DataFrame | None = None
    calibration_history: pd.DataFrame | None = None
    use_source_calibration: bool = False
    timings: dict[str, dict[str, float]] | None = None
    failures: dict[str, dict[str, str]] | None = None
    stages: list[dict] | None = None
    short: _short_series.ShortSeries | None = None
    ended: pd.DataFrame | None = None
    choice: _choice.Choice | None = None
    backup: "Fit | None" = None

    @property
    def first(self) -> Member:
        """Returns a representative for the shared ID and date grid."""
        return next(iter(self.members.values()))

    def subset(self, ids) -> "Fit":
        """Restricts prediction inputs while preserving calibration evidence."""
        if set(ids) != set(self.history["unique_id"]) and needs_panel(
            self.members
        ):
            raise ValueError("Joint models require all series for prediction")
        history = self.history.loc[
            self.history["unique_id"].isin(ids)
        ].reset_index(drop=True)
        members = {
            name: (
                member.subset(ids)
                if isinstance(member, FittedRegression)
                else dataclasses.replace(member, history=history)
            )
            for name, member in self.members.items()
        }
        short = None if self.short is None else self.short.select(ids)
        return dataclasses.replace(
            self, members=members, history=history, short=short
        )

    def predict(self, source: pd.DataFrame | None, model: str) -> pd.DataFrame:
        """Forecasts using a fitted member or the stored ensemble votes."""
        if model != "ensemble" and model not in self.members:
            raise ValueError(f"Unknown model: {model!r}")
        names = self.counts if model == "ensemble" else (model,)
        frames = {
            name: _short_series.predict(self, source, name).assign(model=name)
            for name in names
        }
        if model == "ensemble":
            return combine(frames, self.counts)
        return frames[model]


def combine(frames: dict, counts: dict[str, int]) -> pd.DataFrame:
    """Applies frozen integer votes after checking every forecast key."""
    selected = [frames[name] for name in counts]
    base = selected[0].copy()
    key = ["origin", "unique_id", "ds", "horizon", "reference"]
    for frame in selected[1:]:
        if not frame[key].equals(base[key]):
            raise ValueError("Inconsistent forecast grids")
    matrix = np.column_stack([frame["prediction"] for frame in selected])
    base["model"] = "ensemble"
    base["prediction"] = automatic.weighted_average(
        matrix, np.array(list(counts.values()))
    )
    return base


def _backtests(
    config,
    history,
    windows,
    step,
    lineup,
    *,
    cutoffs=None,
    timings=None,
    stage="validation_seconds",
    refit=True,
    budget=None,
    later=0,
):
    """Evaluates each recipe using only the releases at each origin."""
    runs = _validation_runs.Runs(
        config, history, windows, step, cutoffs, refit, budget, later
    )
    with contextlib.closing(runs):
        return runs.score(lineup, timings, stage)


def compare(
    config,
    history,
    models,
    windows,
    step,
    size,
    budget,
    calibration_windows=0,
    cutoffs=None,
    preset=None,
    exclude=(),
    on_error="raise",
    validation_refit=True,
    stages=None,
    prefer=None,
    weights=None,
    ended=None,
    keep="all",
) -> Fit:
    """Chooses a greedy validation blend, then refits the kept members."""
    if keep not in ("all", "blend"):
        raise ValueError(f"keep accepts 'all' or 'blend', not {keep!r}")
    _refit_schedule.interval(validation_refit, "validation_refit")
    size = _validation.positive(size, "ensemble_size")
    prefix, candidates = plan.prepare(
        config,
        history,
        models,
        windows,
        step,
        cutoffs,
        preset,
        calibration_windows,
        exclude,
    )
    if ended is not None:
        prefix, cutoffs = _ended.schedule(
            config, history, prefix, ended, candidates, windows, step, cutoffs
        )
        windows = step = None
    prefer = _preferred.settle(prefer, candidates, preset, stages, weights)
    timings = {}
    runs = _validation_runs.Runs(
        config,
        prefix,
        windows,
        step,
        cutoffs,
        validation_refit,
        budget,
        calibration_windows,
    )
    validate = functools.partial(runs.score, timings=timings)
    objective = config.objective
    if models is None and preset is None and stages is None:
        past = functools.partial(
            _backtests,
            config,
            prefix,
            None,
            None,
            timings=timings,
            refit=validation_refit,
            budget=budget,
            later=calibration_windows,
        )
        validate = _target_choice.Choice(
            validate,
            past,
            objective,
            candidates,
            1 if config.known else presets.season(config.freq),
        )
    failures = errors.policy(on_error)
    with contextlib.closing(runs):
        if not budget.limited:
            # Nothing can end this comparison early, so no work is wasted.
            runs.start(candidates)
        rows = _timed_search.evaluate(
            budget, candidates, validate, objective, failures, models is None
        )
    rows, counts, records = layers.select(rows, size, objective, stages)
    blending = _preferred.Blending(layers.select, combine, objective, size)
    counts, choice = _preferred.settled(rows, counts, prefer, weights, blending)
    frames = layers.frames(rows)
    validation = pd.concat([rows, combine(frames, counts)], ignore_index=True)
    kept = frames if keep == "all" else counts
    recipes = {name: candidates[name] for name in frames if name in kept}
    state = _deploy(
        config,
        history,
        recipes,
        validation,
        counts,
        budget.report,
        calibration_windows,
        timings,
        budget.failures(failures),
        ended,
    )
    return dataclasses.replace(state, stages=records, choice=choice)


def single(config, history, name, model, calibration_windows, ended=None):
    """Deploys one chosen recipe without fitting a validation leaderboard."""
    plan.validate_windows(calibration_windows)
    recipes = plan.lineup(config, {name: model})
    return _deploy(
        config,
        history,
        recipes,
        plan.empty_validation(),
        {name: 1},
        None,
        calibration_windows,
        {name: {}},
        ended=ended,
    )


def _deploy(
    config,
    history,
    recipes,
    validation,
    counts,
    report,
    calibration_windows,
    timings,
    failures=None,
    ended=None,
):
    """Collects optional calibration evidence before the final refit."""
    calibrate = None
    if calibration_windows:
        panel, windows, cutoffs = history, calibration_windows, None
        if ended is not None:
            # Intervals describe the series that still need forecasts.
            panel, cutoffs = _ended.schedule(
                config, history, history, ended, {}, windows, None, None
            )
            windows = None
        calibrate = functools.partial(
            _backtests,
            config,
            panel,
            windows,
            None,
            cutoffs=cutoffs,
            timings=timings,
            stage="calibration_seconds",
        )
    fit = functools.partial(config.refit, history, ended=ended, timings=timings)
    options = {"failures": failures, "timings": timings}
    members, calibration = _last_fits.run(
        calibrate, fit, recipes, counts, combine, **options
    )
    return Fit(
        history,
        recipes,
        members,
        validation,
        counts,
        report,
        calibration,
        ended=ended,
        **options,
    )
