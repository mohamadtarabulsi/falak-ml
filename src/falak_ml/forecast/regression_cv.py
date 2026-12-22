# SPDX-License-Identifier: SUL-1.0
"""Rolling regression forecasts with optional training diagnostics."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _frozen_windows
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _output
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_window as window
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import _shared
from falak_ml.forecast import _transformed_regression as transformed
from falak_ml.forecast import _validation
from falak_ml.forecast import runner
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.fitted import (
    FittedRegression,
    _training_leads,
)
from falak_ml.forecast.panel import _normalize, prepare
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.training_budget import TrainingBudget
from falak_ml.forecast.transforms import _Transform


@dataclasses.dataclass(frozen=True, eq=False)
class RegressionBacktest:
    """Keeps out-of-sample predictions separate from training diagnostics.

    Attributes:
        predictions: The usual backtest output with one row per model, ID,
            scored forecast origin and lead.
        fitted: In-sample values from each refit, keyed by model, fold_origin,
            unique_id, origin and horizon. Empty when diagnostics are disabled.
    """

    predictions: pd.DataFrame
    fitted: pd.DataFrame


_KEYS = ["unique_id", "ds"]


def _indexed_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """Indexes raw columns for as-of lookup without reading future targets."""
    raw = data.drop(columns=["y"], errors="ignore")
    keys = _normalize(raw.assign(y=0.0), ())
    return raw.set_index(pd.MultiIndex.from_frame(keys[_KEYS]))


@dataclasses.dataclass(frozen=True, eq=False)
class _Inputs:
    """Selects extra training and prediction columns on the runner's grid."""

    source: pd.DataFrame
    known: tuple[str, ...]
    plan: horizon_features.Plan
    sample_weight: str | None
    horizon: int
    shift: int = 0

    def leads(self, steps: int) -> range:
        """Accounts for delayed labels in leads from the last observation."""
        start = steps - self.horizon + self.shift if self.shift else 0
        return range(start + 1, steps + 1)

    @property
    def masked(self) -> bool:
        """Whether to check releases selectively on scored dates only."""
        return bool(self.plan or (self.shift and self.known))

    def _slice(
        self, frame: pd.DataFrame, *, training: bool = False
    ) -> pd.DataFrame:
        keys = pd.MultiIndex.from_frame(frame[_KEYS])
        fields = [*_KEYS, *self.known, "known_at"]
        if training and isinstance(self.sample_weight, str):
            fields.append(self.sample_weight)
        columns = [key for key in self.source if key in fields]
        rows = self.source.reindex(index=keys, columns=columns)
        # A missing row keeps its key, so that errors can name it.
        return rows.reset_index(drop=True).assign(
            **{key: frame[key].to_numpy() for key in _KEYS}
        )

    def training(
        self, history: pd.DataFrame, origin: pd.Timestamp
    ) -> pd.DataFrame:
        """Only a fit consumes weights, matched to released training dates."""
        if not self.masked and self.sample_weight is None:
            return history
        raw = self._slice(history, training=True)
        if self.masked:
            values = _normalize(raw.assign(y=0.0), self.known)
            if (values["known_at"] >= origin).any():
                raise ValueError("known_at must be strictly before origin")
            history[list(self.known)] = values[list(self.known)]
            history.attrs["forecast_known_at"] = _shared.Shared(
                values["known_at"]
            )
        return _sample_weights.align(
            raw, history, self.sample_weight, features=self.known
        )

    def future(self, frame: pd.DataFrame, steps: int) -> horizon_features.Plan:
        """Translates scored leads into fitted leads after any label delay."""
        if not self.masked:
            return ()
        gap = steps - self.horizon
        bridge = tuple((lead, ()) for lead in range(1, gap + self.shift + 1))
        shifted = bridge + tuple(
            (lead + gap, names) for lead, names in self.plan
        )
        values = horizon_features.future(
            self._slice(frame), frame, self.known, shifted, range(1, steps + 1)
        )
        if (values["known_at"] >= frame.attrs["forecast_origin"]).any():
            raise ValueError("known_at must be strictly before origin")
        frame[list(self.known)] = values[list(self.known)]
        return shifted


@dataclasses.dataclass
class _Fold:
    """Owns one model's state over strictly increasing validation origins."""

    model: _Regression
    name: str
    interval: int | None
    fitted: bool | int
    inputs: _Inputs
    recipe: _Transform | None
    roles: window.Roles
    keep_last_n: int | None
    before_predict: hooks.Before | None
    after_predict: hooks.After | None
    training_budget: TrainingBudget | None
    state: FittedRegression | transformed.TransformedRegression | None = None
    index: int = 0
    rows: list[pd.DataFrame] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        """Keeps the model's own limit unless the backtest sets another."""
        self.training_budget = (
            self.training_budget or self.model.training_budget
        )

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Refits or advances from the released history, then forecasts."""
        origin = future.attrs["forecast_origin"]
        steps = future["ds"].nunique()
        # pylint: disable=protected-access
        refitting = self.state is None or (
            self.interval and self.index % self.interval == 0
        )
        plan = self.inputs.future(future, steps)
        schema = self.roles.attach(
            history, self.inputs.source, freq, self.inputs.known, plan
        )
        if refitting:
            prepared = window.prepare(
                self.model,
                self.recipe,
                self.inputs.training(history, origin),
                future,
                schema,
                self.inputs.leads(steps),
                self.inputs.sample_weight,
            )
            prepared = dataclasses.replace(
                prepared, _budget=self.training_budget
            )
            self.state = prepared.fit(
                fitted=self.fitted, keep_last_n=self.keep_last_n
            )
            if self.fitted:
                self.rows.append(
                    self.state.fitted_values().assign(
                        model=self.name, fold_origin=origin
                    )
                )
        inner = (
            self.state._inner
            if isinstance(self.state, transformed.TransformedRegression)
            else self.state
        )
        if not refitting:
            if (plan or self.inputs.shift) and steps != inner._leads[-1]:
                raise ValueError(
                    "Changing delays with known_by_horizon or "
                    "output_chunk_shift require a fresh fit"
                )
            updates = history[history["ds"] >= self.state.origin]
            if not updates.empty:
                updates = input_scales.extend(inner._schema, updates)
                self.state._advance(updates)
        leads, dates = inner._grid(steps)
        if self.inputs.shift:
            future = future[future["ds"].isin(dates)].reset_index(drop=True)
        future = input_scales.extend(inner._schema, future)
        self.index += 1
        return self.state._predict_frame(
            future, leads, dates, self.before_predict, self.after_predict
        )


def regression_backtest(
    data: DataSource,
    models: abc.Mapping[str, _Regression | _Transform],
    *,
    horizon: int,
    windows: int,
    output_chunk_shift: int = 0,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    training_budget: TrainingBudget | None = None,
    keep_last_n: int | None = None,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
    max_history: int | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
    fitted: bool | int = True,
    refit: bool | int = True,
) -> RegressionBacktest:
    """Backtests global regressors and optionally records each training fit.

    Args:
        data: A regular panel with a shared end date. Each series may start
            at a different time. Every fit needs enough history per series.
        models: Named regressions, optionally wrapped with transform.
        horizon: Number of scored periods per forecast.
        windows: Number of rolling origins.
        output_chunk_shift: Skip this many periods from each origin before
            scoring direct or stacked models. A shift of two starts at lead
            3. Changing publication delays require a fresh fit.
        step: Periods between origins. Defaults to horizon.
        freq: Calendar frequency for all series.
        known: Numeric covariates accompanied by known_at releases.
        known_by_horizon: For direct and stacked models, subsets of known
            by scored lead. Omitted leads use all known columns. The delay
            must stay fixed between fits when using this option.
        static: Numeric features constant within each ID.
        categorical: Static labels encoded from the first released history.
        past: Numeric features released alongside each label. Multistep
            forecasting with these features requires direct or stacked models.
        training_budget: Optional caps on training series and rows per
            estimator. Prediction still includes all series.
        sample_weight: Nonnegative weight column available alongside each
            label. Weights apply to training targets on refit only.
        keep_last_n: Optional cap on lag storage and fitted diagnostic dates
            per ID after each fit. Must cover the required feature history.
        before_predict: Optional feature callback on each forecast batch.
        after_predict: Optional prediction callback in original target units.
            Adjustments feed into later recursive steps. Both callbacks run
            on forecasts only, including any unscored bridge periods.
        max_history: Per-series row limit for each fit. Must also cover all
            newly released observations between updates.
        level: Prediction interval coverage, or None to skip calibration.
        calibration_window: Maximum number of released errors per group.
        fitted: Record training predictions on each refit. An integer instead
            replays this many leads for recursive models.
        refit: True refits every window. False fits once. A positive integer
            refits every such number of windows. Between fits, only lags and
            running features and difference anchors advance on release.

    Returns:
        A pair of tables with out-of-sample forecasts and in-sample values.

    Raises:
        TypeError: For unsupported models or invalid diagnostic options.
        ValueError: For invalid data, schedules or insufficient direct leads
            when publication delays grow between refits.
    """
    if isinstance(refit, bool):
        interval = 1 if refit else None
    else:
        interval = _validation.positive(refit, "refit")
    columns = _ragged.names(known)
    fixed = _ragged.names(static)
    observed = _ragged.names(past)
    labels = _ragged.names(categorical)
    horizon = _validation.positive(horizon, "horizon")
    shift = _training_leads(horizon, "direct", output_chunk_shift)[0] - 1
    source = pd.DataFrame()
    if (
        sample_weight is not None
        or known_by_horizon is not None
        or (shift and columns)
        or fixed
        or observed
        or labels
    ):
        data = read_data(data).reset_index(drop=True)
        source = _indexed_inputs(data)
    folds = {}
    for name, model in _output.lineup(models).items():
        recipe = model if isinstance(model, _Transform) else None
        if recipe is not None:
            model = recipe.model
        if not isinstance(model, _Regression):
            raise TypeError("Expected regression or lag_regression models")
        leads = _training_leads(horizon, model.strategy, shift)
        plan = horizon_features.normalize(
            known_by_horizon, columns, leads, model.strategy
        )
        inputs = _Inputs(
            source, columns, plan, sample_weight, horizon + shift, shift
        )
        folds[name] = _Fold(
            model,
            name,
            interval,
            fitted,
            inputs,
            recipe,
            window.Roles(fixed, observed, labels),
            keep_last_n,
            before_predict,
            after_predict,
            training_budget,
        )
    # Per-lead and shifted forecasts check selected releases in _Inputs.
    panel = prepare(
        data,
        freq=freq,
        known=() if known_by_horizon or shift else columns,
        allow_unequal_starts=True,
    )
    predictions, _ = runner.evaluate(
        panel,
        folds,
        horizon=horizon,
        windows=_validation.positive(windows, "windows"),
        step=step,
        ensemble=False,
        select=False,
        live=False,
        output_chunk_shift=shift,
        max_history=max_history,
        level=level,
        calibration_window=calibration_window,
        visit=_frozen_windows.forecast_windows,
    )
    rows = [frame for fold in folds.values() for frame in fold.rows]
    diagnostics = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return RegressionBacktest(predictions, diagnostics)
