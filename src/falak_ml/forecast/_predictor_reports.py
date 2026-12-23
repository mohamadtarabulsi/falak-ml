# SPDX-License-Identifier: SUL-1.0
"""Expose forecast and diagnostic methods on a fitted predictor."""

from collections import abc
import copy
import functools

import pandas as pd

from falak_ml.forecast import _backup_model
from falak_ml.forecast import _brief_board
from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _choice
from falak_ml.forecast import _ended
from falak_ml.forecast import _fallback_report
from falak_ml.forecast import _missing_inputs
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_importance as importance
from falak_ml.forecast import _predictor_inputs as inputs
from falak_ml.forecast import _predictor_panel as panel
from falak_ml.forecast import _predictor_ranges
from falak_ml.forecast import _predictor_summary as summary
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast import no_change
from falak_ml.forecast.data import DataSource, read_data


class Reports(_predictor_ranges.Ranges):
    """Read-only operations on a predictor's current fit."""

    _config: fitting.Config
    _fit: fitting.Fit | None

    @property
    def _state(self) -> fitting.Fit:
        if self._fit is None:
            raise ValueError("Call fit before using the predictor")
        return self._fit

    @property
    def input_schema(self) -> dict[str, object]:
        """Returns a detached copy of the calendar and input declarations."""
        return self._config.features()

    @property
    def is_fit(self) -> bool:
        """Returns whether fit or load supplied a usable predictor state."""
        return self._fit is not None

    @property
    def model_best(self) -> str:
        """Returns the validation leader or the sole unvalidated candidate."""
        board = self.leaderboard()
        if board.empty:
            return next(iter(self._state.members))
        return board["model"].iloc[0]

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the next forecast date."""
        return self._state.first.origin

    @property
    def filled(self) -> pd.DataFrame:
        """Returns the values that max_gap placed in the current history."""
        return _short_gaps.report(_short_series.panel(self._state))

    @property
    def short_series(self) -> pd.DataFrame:
        """Lists the series below min_history and how each model treats them.

        A fitted model forecasts a series that covers its inputs. Otherwise
        the baseline repeats the last complete cycle or the last value.
        """
        return _short_series.report(self._state)

    @property
    def ended_series(self) -> pd.DataFrame:
        """Lists the series kept by keep_ended and the windows they reached."""
        return _ended.report(self._state)

    @property
    def model_names(self) -> tuple[str, ...]:
        """Returns completed candidates in search order, then the blend."""
        return (*self._state.members, "ensemble")

    @property
    def weights(self) -> dict[str, float]:
        """Returns the validation blend, including zero-weight members."""
        fit = self._state
        total = sum(fit.counts.values())
        return {n: fit.counts.get(n, 0) / total for n in fit.members}

    @property
    def choice(self) -> _choice.Choice | None:
        """Explains the weights. Print it to read the reason."""
        return self._state.choice

    @property
    def search_report(self) -> _budget.SearchReport | None:
        """Returns stopping details when a validation budget was set."""
        return self._state.report

    def ensemble_stages(self) -> pd.DataFrame:
        """Returns the selection boundaries and votes of each fitted stage."""
        return pd.DataFrame(copy.deepcopy(self._state.stages))

    def leaderboard(self, *, brief: bool = False) -> pd.DataFrame:
        """Ranks the models by their forecasts of past dates.

        With windows as a number, the ensemble is scored on the dates that
        chose its weights, which flatters it. For an honest number pass
        windows=(3, 2) to fit, which scores the last two dates only, or
        call predictor_leaderboard(predictor, data) with later data.

        Args:
            brief: Show only the loss that ranks the models, total_bias and
                status. total_bias is the sum of all errors as a share of the
                sum of all outcomes, so -0.03 means 3% too low in total.
                status is tied when the past dates cannot tell a model from
                the best one with 95% confidence, worse when they can and
                too_few with fewer than 8 dates.
        """
        rows, objective = self._state.validation, self._config.objective
        if rows.empty:
            return pd.DataFrame(columns=["model"])
        board = objective.leaderboard(rows)
        return _brief_board.shorten(board, rows, objective) if brief else board

    def compare_no_change(
        self, *, target: str = "level", confidence: float = 0.95
    ) -> no_change.NoChangeReport:
        """Tests whether any model beats repeating the last released value.

        See the function of the same name. Squared metrics compare squared
        errors, and metrics without a daily value compare absolute errors.
        """
        return no_change.compare_no_change(
            self._state.validation,
            metric=no_change.closest(self._config.objective.metric),
            target=target,
            confidence=confidence,
        )

    def fallback_report(
        self, *, confidence: float = 0.95
    ) -> _fallback_report.FallbackReport:
        """Shows how much accuracy the backup model for missing inputs costs.

        Both models forecast the same past dates with everything else equal.

        Args:
            confidence: Level of the range around the extra error.
        """
        return _fallback_report.build(self._config, self._state, confidence)

    def failed_models(self) -> pd.DataFrame:
        """Lists candidates that failed or ran out of time, with the reason."""
        return errors.report(self._state.failures)

    def fit_summary(self) -> pd.DataFrame:
        """Returns model details, original fit times, weights and scores."""
        return summary.describe(self._state, self.leaderboard(), self.weights)

    def validation_predictions(self) -> pd.DataFrame:
        """Returns the observed validation rows with per-origin forecasts."""
        return self._state.validation.copy()

    def calibration_predictions(self) -> pd.DataFrame:
        """Returns held-out forecasts and outcomes after blend selection."""
        return calibration.evidence(self._state).copy()

    def get_model(self, name: str) -> fitting.Member:
        """Returns an independent copy of one fitted candidate."""
        if name not in self._state.members:
            raise ValueError(f"Unknown candidate: {name!r}")
        return copy.deepcopy(self._state.members[name])

    def make_future_dataframe(
        self, history: DataSource | None = None
    ) -> pd.DataFrame:
        """Returns future IDs and dates for current or replacement history."""
        if history is None:
            return _short_series.grid(self._state)
        return panel.grid(self._config, self._state, history)

    def predict_panel(
        self,
        history: DataSource,
        future: DataSource | None = None,
        *,
        models: abc.Sequence[str] | str | None = None,
    ) -> pd.DataFrame:
        """Forecasts from released histories for current IDs, new IDs or both.

        Supply planned features on the grid from make_future_dataframe(history).
        Omitting models returns all members and the frozen ensemble.
        """
        return panel.issue(
            self._config, self._state, history, future, models=models
        )

    @_backup_model.covered
    def predict(
        self,
        future: DataSource | None = None,
        *,
        model: str = "ensemble",
    ) -> pd.DataFrame:
        """Forecasts with the frozen blend or a named candidate.

        Include known_at and each selected covariate for its target date.
        Values must have been published strictly before the current origin.
        With missing_inputs, the fallback column marks the forecasts from
        the backup model.
        """
        fit = self._state
        source = None if future is None else read_data(future)
        grid = functools.partial(_short_series.grid, fit)
        with _missing_inputs.explained(self._config, source, grid):
            return fit.predict(source, model)

    def evaluate(
        self,
        data: DataSource,
        *,
        models: abc.Sequence[str] | str | None = None,
    ) -> pd.DataFrame:
        """Scores the next horizon without reselecting or updating.

        Supply observed targets and any declared known features, with the
        exact keys from make_future_dataframe. Targets never enter predict.
        Rows with a blank y are not scored, and a warning counts them.
        Pass one name or a sequence to run only those models. Requesting
        "ensemble" includes its voted members with the original weights.
        """
        rows = panel.observed(self._config, self._state, data, models=models)
        return self._config.objective.leaderboard(rows)

    def feature_importance(
        self,
        data: DataSource,
        *,
        model: str = "ensemble",
        features: abc.Sequence[str] | None = None,
        method: str = "permutation",
        repeats: int = 5,
        seed: int = 0,
        time_limit: float | None = None,
        subsample_size: int | None = None,
        relative: bool = False,
        confidence_level: float = 0.95,
    ) -> pd.DataFrame:
        """Measures held-out loss increases for a frozen candidate or blend.

        Supply the next horizon as for evaluate. Sampling selects
        whole series. The time limit in seconds applies between rounds.
        See docs/predictor-importance.md for methods, scores and intervals.
        """
        options = importance.Options(
            method,
            repeats,
            seed,
            time_limit,
            subsample_size,
            relative,
            confidence_level,
        )
        fit, data = _short_series.without(self._state, data)
        experiment = importance.Experiment(fit, self._config, model)
        return experiment.measure(
            *inputs.split(self._config, _short_series.grid(fit), data),
            features=features,
            options=options,
        )

    def panel_predictions(
        self,
        data: DataSource,
        *,
        windows: int = 1,
        step: int | None = None,
        models: abc.Sequence[str] | str | None = None,
    ) -> pd.DataFrame:
        """Forecasts and joins actuals on independent rolling windows.

        Include a full context before the scored suffix for each series.
        Include current IDs, new IDs or both in the same panel. The first
        issue date must be at least the predictor origin. Later windows
        incorporate released observations without retraining or reselection.
        Only requested models and their voted members replay each window.
        The step defaults to the forecast horizon. See docs/predictor-panel.md.
        """
        return panel.predict(
            self._config,
            self._state,
            data,
            windows=windows,
            step=step,
            models=models,
        )

    def evaluate_panel(
        self,
        data: DataSource,
        *,
        windows: int = 1,
        step: int | None = None,
        models: abc.Sequence[str] | str | None = None,
    ) -> pd.DataFrame:
        """Scores independent panel predictions with the configured objective.

        Requested models share the same grid. Overlapping
        windows score each origin and lead separately. For mase and rmsse, the
        usual change of a new series comes from its rows before all windows.
        """
        return panel.evaluate(
            self._config,
            self._state,
            data,
            windows=windows,
            step=step,
            models=models,
        )
