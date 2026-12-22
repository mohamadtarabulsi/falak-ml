# SPDX-License-Identifier: SUL-1.0
"""Select native quantile and path forecasters on released outcomes."""

from collections import abc
import dataclasses
import os
from typing import Any, Literal, Self

import pandas as pd

from falak_ml.forecast import _auto_quantiles_io as archive
from falak_ml.forecast import _budget, _integer_steps
from falak_ml.forecast import _quantile_update, objects
from falak_ml.forecast import _predictor_selection as selection
from falak_ml.forecast import _quantile_search as trials
from falak_ml.forecast import _quantile_candidates as candidates
from falak_ml.forecast import _quantile_schedule as plans
from falak_ml.forecast import _candidate_errors as errors, _choice
from falak_ml.forecast import _quantile_compact, _quantile_evidence
from falak_ml.forecast import _quantile_holdout
from falak_ml.forecast import _quantile_series as series
from falak_ml.forecast import _objective as objectives, _preferred
from falak_ml.forecast import _untested_quantiles
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.stack import Stack
from falak_ml.forecast.step_index import StepIndex


@_integer_steps.timed
@dataclasses.dataclass(frozen=True, eq=False)
class AutoQuantiles(_quantile_evidence.Evidence, _integer_steps.Timed):
    """Quantile selection evidence and recipe for subsequent forecast dates.

    Attributes:
        selected_model: Best model on released validation targets.
        leaderboard: Ranked pinball loss, WQL and scored target counts.
        validation: Rolling quantiles paired with released outcomes.
        future: Live forecasts from the selected recipe.
        fits: Evidence counts, plus weights for linear blends only.
        search: Final progress when a budget or callback was supplied.
        skipped_models: Candidates never started after a budget stop.
        choice: Why the selected model won. Print it to read the reason.
    """

    selected_model: str
    leaderboard: pd.DataFrame
    validation: pd.DataFrame
    future: pd.DataFrame
    fits: pd.DataFrame
    _cutoff: pd.Timestamp
    _models: dict = dataclasses.field(repr=False)
    _levels: tuple[float, ...] = dataclasses.field(repr=False)
    _options: dict = dataclasses.field(repr=False)
    _schema: dict = dataclasses.field(repr=False)
    _stack: Stack | None = dataclasses.field(repr=False)
    _history: pd.DataFrame = dataclasses.field(repr=False)
    _live: pd.DataFrame = dataclasses.field(repr=False)
    _issued: pd.DataFrame = dataclasses.field(repr=False)
    _policy: dict = dataclasses.field(repr=False)
    _legacy: bool = dataclasses.field(repr=False, default=False)
    _failures: dict | None = dataclasses.field(repr=False, default=None)
    _objective: objectives.PredictorObjective | None = dataclasses.field(
        repr=False, default=None
    )
    search: _budget.SearchReport | None = None
    skipped_models: tuple[str, ...] = ()
    choice: _choice.Choice | None = None
    _rules: object = dataclasses.field(repr=False, default=None)
    _short: pd.DataFrame | None = dataclasses.field(repr=False, default=None)
    _clock: StepIndex | None = dataclasses.field(repr=False, default=None)

    @property
    def model_names(self) -> tuple[str, ...]:
        """Names of all successfully issued forecasts, including any blend."""
        return tuple(self._issued["model"].unique())

    @property
    def model_best(self) -> str:
        """Best individual model or blend on the released validation rows."""
        return self.selected_model

    def compact(self, models: selection.Models = None) -> "AutoQuantiles":
        """Keep the winner or a shortlist, including any blend dependencies.

        Selection uses the original ranking and tie order among retained
        recipes. The copy omits search and failure reports.
        """
        return _quantile_compact.compact(self, models, _finish)

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Writes native recipes, validation evidence and live predictions."""
        with objects.fallback(self, path, data_only):
            if self._rules is not None or self._clock is not None:
                raise ValueError(
                    "Archives need dates and no max_gap, min_history or "
                    "keep_ended"
                )
            archive.save(self, path, plans.config, candidates.lineup, _finish)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> Self:
        """Validates an archive and replays selection on saved predictions."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return archive.load(path, plans.config, candidates.lineup, _finish)

    def refresh(self, data: DataSource) -> "AutoQuantiles":
        """Reruns successful recipes without the original budget or callback."""
        return _quantile_update.refresh(self, data, compete)

    def advance(self, data: DataSource) -> "AutoQuantiles":
        """Score the next window and reuse previous candidate forecasts."""
        return _quantile_update.advance(self, data, _finish)

    def predict_quantiles(
        self,
        data: DataSource | None = None,
        *,
        model: str | None = None,
        models: selection.Models = None,
    ) -> pd.DataFrame:
        """Returns issued quantiles or refits requested recipes on newer data.

        Defaults to the validation winner. Pass models for multiple forecasts
        in caller order. Blends keep their original weights and share refits.
        """
        requested = selection.quantiles(
            self.model_names, self.selected_model, model, models
        )
        if data is None:
            return candidates.ordered(self._issued, requested)
        recipes = candidates.required(self._models, requested)
        source = series.read(data, self._rules)
        _, rows, _ = candidates.run(
            source,
            recipes,
            self._levels,
            self._options,
            self._schema,
            self._policy,
            predict=True,
        )
        if rows["origin"].iat[0] < self._cutoff:
            raise ValueError("Cannot predict before the selection cutoff")
        if candidates.BLEND in requested:
            blended = trials.annotate(rows, self._stack.apply(rows))
            rows = pd.concat([rows, blended])
        rows = candidates.ordered(rows, requested)
        return series.join(rows, source.baseline(self._levels))

    def predict(
        self,
        data: DataSource | None = None,
        *,
        model: str | None = None,
        models: selection.Models = None,
    ) -> pd.DataFrame:
        """Returns the median point forecast on the requested grid."""
        if 0.5 not in self._levels:
            raise ValueError("Median prediction requires quantile 0.5")
        rows = self.predict_quantiles(data, model=model, models=models)
        medians = rows.loc[rows["quantile"] == 0.5].drop(columns="quantile")
        return medians.reset_index(drop=True)


def auto_quantiles(
    data: DataSource,
    models: Forecasters | None = None,
    *,
    horizon: int | abc.Sequence[int],
    windows: int | Literal["auto"] = "auto",
    preset: str | None = None,
    point_models: Forecasters | None = None,
    calibration_windows: int = 9,
    on_error: str = "raise",
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    max_history: int | None = None,
    average: str = "micro",
    horizon_weight: abc.Sequence[float] | None = None,
    ensemble: bool | str = True,
    by: abc.Sequence[str] = ("horizon",),
    min_samples: int = 8,
    prefer: str | None = None,
    time_limit: float | None = None,
    patience: int | None = None,
    on_candidate: trials.OnCandidate | None = None,
) -> AutoQuantiles:
    """Compares native quantiles and sampled paths on rolling origins.

    Args:
        data: Regular panel with target releases and any known future rows.
        models: Named quantile or sample path recipes instead of a preset.
        horizon: Number of steps or strictly increasing leads to compare.
        windows: Past forecast dates to score, or "auto" for up to five.
        preset: Lineup if models is omitted. Use boosted (default), forest,
            local, statistical, counts, all, pretrained_fast, pretrained,
            pretrained_ensemble or best.
        point_models: Point forecasters to calibrate alongside native models.
            Set models={} for a competition of calibrated points alone.
        calibration_windows: Earlier origins used for signed residuals by lead.
        on_error: Raise candidate errors or "skip" incomplete candidates.
        quantiles: Probabilities that every direct quantile output returns.
        step: Distance between origins. Defaults to the last lead.
        freq: Panel frequency.
        known: Covariates released before issuance through the horizon.
        past: Numeric covariates released with the historical target.
        static: Numeric constants per series.
        categorical: Static categories per series.
        max_history: Optional rolling length of published history.
        average: Score and fit on pooled pinball (micro) or series WQL (macro).
        horizon_weight: Lead weights for both ranking and fitting the blend.
        ensemble: Score a convex blend of the models (True), fit trees per
            level ('boosted') or across levels ('pooled'), or skip it (False).
        by: Blend grouping dimensions from horizon and unique_id.
        min_samples: Released target count per group before fitting weights.
        prefer: Candidate to keep unless another beats it with 90% confidence
            over at least three dates. Pretrained presets set it.
        time_limit: Soft seconds checked between trials, before ensembling.
        patience: Stop after this many completed trials without improvement.
        on_candidate: Called with (name, scores or None, progress) per trial.

    Returns:
        Rolling evidence and forecasts for the winning model. Ties follow
        candidate order, blend last. Test the winner on later dates.
    """
    return compete(
        data,
        models,
        preset=preset,
        point_models=point_models,
        calibration_windows=calibration_windows,
        on_error=on_error,
        time_limit=time_limit,
        patience=patience,
        on_candidate=on_candidate,
        horizon=horizon,
        windows=windows,
        quantiles=quantiles,
        step=step,
        freq=freq,
        known=known,
        past=past,
        static=static,
        categorical=categorical,
        max_history=max_history,
        average=average,
        horizon_weight=horizon_weight,
        ensemble=ensemble,
        by=by,
        min_samples=min_samples,
        prefer=prefer,
    )


def compete(
    data: DataSource,
    models: Forecasters | None,
    *,
    preset: str | None = None,
    point_models: Forecasters | None = None,
    calibration_windows: int = 9,
    on_error: str = "raise",
    time_limit: float | None = None,
    patience: int | None = None,
    on_candidate: trials.OnCandidate | None = None,
    objective: objectives.Objective | None = None,
    rules: Any = None,
    **schedule: Any,
) -> Any:
    """Runs both distribution entry points with the requested ranking rule.

    Returns:
        An AutoQuantiles, or an Untested forecast if the windows are SKIP.
    """
    source = series.read(data, rules)
    if schedule["windows"] is _untested_quantiles.SKIP:
        return _untested_quantiles.fit(source, models, preset, schedule)
    levels, options, policy = plans.resolve(
        source.frame, schedule, calibration_windows if point_models else 0
    )
    lineup = candidates.lineup(
        models,
        levels,
        preset,
        point_models=point_models,
        calibration_windows=calibration_windows,
        options=options,
        data=source.frame,
        room=(
            plans.room(source.frame, options, policy)
            if models is None
            else None
        ),
    )
    policy["prefer"] = _preferred.settle(policy["prefer"], lineup, preset)
    schema = {}
    failures = errors.policy(on_error)
    search = trials.Search(
        lineup, policy, objective, time_limit, patience, on_candidate
    )
    issued = candidates.run(
        source,
        lineup,
        levels,
        options,
        schema,
        policy,
        failures=failures,
        search=search,
    )
    return _finish(
        *issued,
        levels,
        options,
        schema,
        policy,
        failures=failures,
        objective=objective,
        search=search.budget.report,
        skipped_models=search.skipped_models,
        rules=rules,
        short=source.baseline(levels),
    )


def _finish(
    history,
    live,
    lineup,
    levels,
    options,
    schema,
    policy,
    *,
    legacy=False,
    failures=None,
    objective=None,
    search=None,
    skipped_models=(),
    rules=None,
    short=None,
):
    """Replays selection using only released validation targets."""
    policy = _preferred.retained(policy, lineup)
    released = history["available_at"] < live["origin"].iat[0]
    history = history.assign(actual=history["actual"].where(released, 0.0))
    raw_live = live
    # Version one used equal row weights for every blend.
    blend_policy = (
        dict(policy, average="micro", horizon_weight=None) if legacy else policy
    )
    validation, live, fitted = trials.select(
        history, live, lineup, blend_policy
    )
    board = _quantile_holdout.select(validation, policy, objective)
    best, choice = _quantile_holdout.winner(
        board, validation, policy, objective
    )
    issued = series.join(live, short)
    return AutoQuantiles(
        selected_model=best,
        leaderboard=board,
        validation=validation,
        future=issued.loc[issued["model"] == best].reset_index(drop=True),
        fits=pd.DataFrame() if fitted is None else fitted.fits,
        _cutoff=live["origin"].iat[0],
        _models=lineup,
        _history=history,
        _live=raw_live,
        _issued=issued,
        _policy=policy,
        _legacy=legacy,
        _levels=levels,
        _options=options,
        _schema=schema,
        _stack=fitted,
        _failures=failures,
        _objective=objective,
        search=search,
        skipped_models=skipped_models,
        choice=choice,
        _rules=rules,
        _short=short,
    )
