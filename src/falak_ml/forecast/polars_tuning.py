# SPDX-License-Identifier: SUL-1.0
"""Select regression and feature settings on native Polars windows."""

from __future__ import annotations

from collections import abc
import copy
import dataclasses
from typing import Any, TYPE_CHECKING

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _types
from falak_ml.forecast import (
    _polars_starts,
    _polars_categories,
    _polars_categories_cal,
    _polars_search,
    _polars_loss,
    _budget,
    _objective,
    _validation,
    polars_calibration,
    polars_group,
    polars_input,
    polars_options,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_categories import (
    categorical_polars_cv,
    CategoricalPolars,
    fit_categorical_polars,
)
from falak_ml.forecast.polars_cv import polars_cv
from falak_ml.forecast.polars_fit import fit_polars

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast.polars_fitted import PolarsFitted

_Settings = abc.Mapping[str, abc.Mapping[str, Any]]
_Suggest = abc.Callable[[Any], Any]


@dataclasses.dataclass(frozen=True)
class PolarsTuningResult:
    """Comparison on released outcomes and a fresh fit of the winning model.

    Attributes:
        fitted: The winning model trained on the available history. A
            search with categorical inputs returns a CategoricalPolars.
        best_model: Name of the winning candidate.
        leaderboard: Scores of completed candidates in selection order.
        backtest: Rolling forecasts, including any as yet unreleased labels
            represented by nulls, for all completed candidates.
        search: Evaluation counts and stop reason when using a budget.
        holdout: Winner's scores on the reserved origins, if requested.
        holdout_predictions: Rolling forecasts on those origins.
        parameters: Sampled parameters keyed by adaptive candidate name.
        failures: One row per skipped candidate with stage and message.
    """

    fitted: PolarsFitted | CategoricalPolars
    best_model: str
    leaderboard: pl.DataFrame
    backtest: pl.DataFrame
    search: _budget.SearchReport | None
    holdout: pl.DataFrame | None = None
    holdout_predictions: pl.DataFrame | None = None
    parameters: dict[str, dict[str, Any]] = dataclasses.field(
        default_factory=dict
    )
    failures: pl.DataFrame = dataclasses.field(
        default_factory=_polars_search.failure_table
    )

    _holdout_step: int | None = dataclasses.field(default=None, repr=False)

    _snapshot: PolarsFitted | CategoricalPolars = dataclasses.field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        # Pin holdout errors to the original origin even after fitted.update().
        snapshot = copy.copy(self.fitted)
        if isinstance(snapshot, CategoricalPolars):
            model = copy.copy(snapshot.model)
            snapshot = dataclasses.replace(snapshot, model=model)
        object.__setattr__(self, "_snapshot", snapshot)

    @property
    def best_params(self) -> dict[str, Any]:
        """Return the winning trial parameters, empty for a static lineup."""
        return self.parameters.get(self.best_model, {}).copy()

    def calibrate(
        self,
        *,
        level: float = 0.9,
        calibration_window: int | None = None,
        asymmetric: bool = False,
    ) -> (
        polars_calibration.CalibratedPolars
        | _polars_categories_cal.CalibratedCategoricalPolars
    ):
        """Pair the final fit with held-out errors without new training.

        Reserve holdout windows when tuning. For overlapping horizons,
        keep disjoint windows starting with the latest origin and working
        backward. Only outcomes released before the final forecast origin
        enter the interval estimates. Selection errors are never used.
        Call update() on the calibrated model to advance its origin.
        """
        final = self._snapshot
        labeled = isinstance(final, CategoricalPolars)
        model = polars_calibration.from_holdout(
            self.holdout_predictions,
            final.model if labeled else final,
            self._holdout_step,
            level,
            calibration_window,
            asymmetric,
        )
        if labeled:
            return _polars_categories_cal.CalibratedCategoricalPolars(
                model, final._schema  # pylint: disable=protected-access
            )
        return model


def _snapshot(data, shared, plans, categorical):
    """Freeze the projected input once for fair comparisons and refitting."""
    groups = shared.get("groupby", ())
    if isinstance(groups, str) or not isinstance(groups, abc.Sequence):
        raise ValueError("groupby must be a sequence of column names")
    labels = dict.fromkeys(groups)
    for plan in plans.values():
        transforms = plan.get("group_lag_transforms")
        if isinstance(transforms, abc.Sequence):
            for group in transforms:
                if isinstance(group, polars_group.LagGroup):
                    labels.update(dict.fromkeys(group.groupby or ()))
    weight = shared.get("sample_weight")
    fields = polars_input.columns(
        shared.get("known", ()),
        shared.get("past", ()),
        shared.get("static", ()),
        (),
        tuple(labels),
        weight,
    )
    freq = shared.get("freq", "D")
    if categorical:
        data, fields, names = _polars_categories.split(
            data, fields, categorical, freq
        )
    frame = polars_input.read(
        data,
        fields,
        freq,
        sample_weight=weight,
        # Each candidate enforces its own required fields in polars_cv.
        allow_missing=any(
            plan.get("known_by_horizon") is not None for plan in plans.values()
        ),
    )
    if categorical:
        frame = _polars_categories.attach(frame, data, names)
    return frame


def _selection(frame, holdout, step, horizon, freq):
    """End selection before the first reserved origin, even if leads overlap."""
    if holdout is None:
        return frame
    count = _validation.positive(holdout, "holdout")
    stride = horizon if step is None else _validation.positive(step, "step")
    panel = polars_input.align(frame, freq, horizon)
    first = panel.count - horizon - (count - 1) * stride
    selected = frame.filter(panel.frame["step"] < first)
    if first <= 0 or (
        selected["unique_id"].n_unique() != frame["unique_id"].n_unique()
    ):
        raise ValueError("Too few timestamps before holdout for every series")
    return selected


def tune_polars(
    data: polars_input.Source,
    models: polars_options.Models | None = None,
    *,
    horizon: int | abc.Sequence[int],
    windows: int,
    holdout: int | None = None,
    step: int | None = None,
    refit: bool | int = True,
    metric: _objective.Metric = "mae",
    direction: bool = False,
    direction_penalty: float | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    configurations: _Settings | None = None,
    categorical: abc.Sequence[str] = (),
    max_categories: int = 64,
    time_limit: float | None = None,
    patience: int | None = None,
    loss: abc.Callable[..., Any] | None = None,
    suggest: _Suggest | abc.Mapping[str, _Suggest] | None = None,
    trials: int = 10,
    seed: int = 0,
    sampler_factory: _types.SamplerFactory | None = None,
    on_trial: _types.OnTrial | None = None,
    storage: Any = None,
    study_name: str | None = None,
    resume: bool = False,
    on_error: str = "raise",
    **options: Any,
) -> PolarsTuningResult:
    """Select a Polars regressor on historical forecasts and refit the winner.

    Args:
        data: Polars, pandas, LazyFrame, CSV or Parquet history.
        models: Ordered mapping of candidate names to untrained regressors.
        horizon: Lead count or a strictly increasing list of positive leads.
        windows: Number of historical origins for selecting the winner.
        holdout: Number of additional final origins reserved for scoring
            only the winner. Selection ends before the first such origin.
            Restart the refit schedule there, then fit on all history.
        step: Origin spacing in periods, defaulting to the largest lead.
        refit: Refit at every origin, freeze the first fit, or refit every
            specified number of origins.
        metric: Use "mae", "rmse", "wape", "smape", "balanced" or a custom
            Ranking.
        direction: Minimize wrong-direction rate first, then value error.
        direction_penalty: Cost in metric units for each direction miss.
        horizon_weight: Nonnegative weights indexed from one through the
            maximum requested lead. Zero excludes a lead from scoring.
        configurations: Per-candidate feature or transform options, such
            as lags, strategy, differences and scaling.
        categorical: Fields from known, past or static that hold strings,
            integers or true and false.
            Every refit learns their labels from the rows released by then.
        max_categories: Allowed distinct labels per categorical field.
        time_limit: Soft evaluation budget in seconds. Finish the current
            candidate, then check the budget before starting the next.
        patience: Stop after this many candidates without improvement.
        loss: Minimize loss(fold, train_df=history) averaged over origins.
            Both arguments are native Polars frames with released labels.
        suggest: Optuna trial to estimator or (estimator, options) pair,
            or an ordered mapping of family names to these functions.
        trials: Total number of adaptive evaluations, including replays.
        seed: Unsigned 32-bit sampler seed.
        sampler_factory: Build a sampler from a family name and derived seed.
        on_trial: Receive (candidate_name, family, frozen_trial) after tell.
        storage: Optional Optuna backend or database URL for persistence.
        study_name: Unique name for this validation problem with storage.
        resume: Re-evaluate prior winners before suggesting more trials.
        on_error: Raise on failures, or "skip" a candidate that fails in a
            validation window and list it in failures.
        **options: Shared fit_polars options. The fitted, keep_last_n and
            short controls apply only to the final fit, and short is "skip"
            by default.

    Returns:
        A native Polars leaderboard, rolling predictions, optional search
        diagnostics and the winning fit. Ties follow candidate order.
    """
    engine = _library("polars")
    lineup = polars_options.resolve_models(models)
    leads = polars_options.normalize_leads(horizon)
    objective = _polars_loss.ranking(
        leads, metric, direction, direction_penalty, horizon_weight
    )
    keys = objective.keys
    if loss is not None:
        if (
            not callable(loss)
            or direction
            or metric != "mae"
            or direction_penalty is not None
            or horizon_weight is not None
        ):
            raise ValueError("Use callable loss with default ranking settings")
        keys = ["loss"]
    budget = _budget.Budget(time_limit, patience, keys)
    failures = errors.policy(on_error)
    final = {
        key: options.pop(key)
        for key in ("fitted", "keep_last_n", "short")
        if key in options
    }
    final.setdefault("short", "skip")
    if suggest is not None and (
        models is not None
        or configurations is not None
        or "fit_kwargs" in options
    ):
        raise ValueError(
            "Use suggest without models, configurations or fit_kwargs"
        )
    plans = _polars_search.plans(lineup, configurations, options)
    frame = _snapshot(data, options, plans, categorical)
    selection = _selection(
        frame, holdout, step, leads[-1], options.get("freq", "D")
    )
    board = []
    history = []
    names = []
    cv = dict(horizon=horizon, windows=windows, step=step, refit=refit)
    fit, evaluate = fit_polars, polars_cv
    if categorical:
        labels = dict(
            categorical=tuple(categorical), max_categories=max_categories
        )
        cv.update(labels)
        final.update(labels)
        fit, evaluate = fit_categorical_polars, categorical_polars_cv

    def observe(name, predictions):
        names.append(name)
        common = _polars_starts.shared([*history, predictions])
        # A candidate with longer lags can start later for a new series.
        changed = history and common[0].height < history[0].height
        history[:] = common
        first = 0 if changed else len(board)
        board[first:] = [
            _polars_loss.evaluate(key, rows, objective, loss, selection)
            for key, rows in zip(names[first:], common[first:], strict=True)
        ]
        return board[-1]

    parameters = _polars_search.search(
        selection,
        lineup,
        plans,
        options,
        cv,
        observe,
        evaluate,
        budget,
        keys,
        suggest,
        trials,
        seed,
        sampler_factory,
        on_trial,
        storage,
        study_name,
        resume,
        objective,
        loss,
        leads[-1],
        failures,
    )
    leaderboard = _polars_search.ranking(board, keys, failures)
    best = leaderboard["model"][0]
    holdout_scores = holdout_predictions = None
    if holdout is not None:
        holdout_predictions = evaluate(
            frame,
            {best: lineup[best]},
            include_reference=True,
            **{**cv, "windows": holdout},
            **plans[best],
        )
        holdout_scores = _polars_loss.evaluate(
            best, holdout_predictions, objective, loss, frame
        )
    fitted = fit(
        frame, {best: lineup[best]}, horizon=horizon, **plans[best], **final
    )
    return PolarsTuningResult(
        fitted,
        best,
        leaderboard,
        engine.concat(history),
        budget.report,
        holdout_scores,
        holdout_predictions,
        parameters,
        _polars_search.failure_table(failures),
        _holdout_step=step,
    )
