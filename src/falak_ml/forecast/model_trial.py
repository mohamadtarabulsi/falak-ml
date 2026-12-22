# SPDX-License-Identifier: SUL-1.0
"""Try a new model beside the live one before switching."""

import pathlib
import typing
import warnings

import pandas as pd

from falak_ml.forecast import _append_log
from falak_ml.forecast import _log_tables as tables
from falak_ml.forecast import _row_loss
from falak_ml.forecast import _trial_entries as entries
from falak_ml.forecast import _trial_report
from falak_ml.forecast import _trial_rules
from falak_ml.forecast.data import DataSource, read_data


class ModelTrial:
    """Runs a new model beside the live one and says when to switch.

    Both models forecast the same dates. The forecasts are logged before the
    outcomes arrive, in a file that accepts no changes. You can read the
    report after every date without raising the chance of a false answer.

    Attributes:
        live: The model in use. Save it as usual after every update.
        candidate: The new model. Save it too.
    """

    def __init__(
        self,
        live: _trial_rules.Model,
        candidate: _trial_rules.Model,
        path: str | pathlib.Path,
        *,
        min_gain: float = 0.01,
        confidence: float = 0.95,
        metric: _row_loss.Metric | None = None,
        freq: str | None = None,
        replay: bool = False,
    ):
        """Starts a trial, or continues the one in the file.

        Args:
            live: The model in use, a fitted Predictor or LivePredictor. Pass
                a name if it runs elsewhere, and log it with record.
            candidate: The new model, in the same forms.
            path: File of the log on a local disk. Its folder must exist.
            min_gain: Smallest share of the error that a switch must remove
                to be worth it.
            confidence: Chance that the trial never says switch when the gain
                is min_gain or less. The same holds for keep when it is more.
            metric: Error to compare, by the names of Predictor or a
                function. The default is the metric of the live predictor,
                or mae for a model that runs elsewhere.
            freq: Time between dates, needed if both models run elsewhere.
            replay: Count forecasts of dates that have passed, to try a trial
                on history. The report then says so.

        Raises:
            ValueError: Models that differ in horizon, freq or next date, or
                a file with other rules.
        """
        options = {
            "min_gain": min_gain,
            "confidence": confidence,
            "metric": metric,
            "freq": freq,
            "replay": replay,
        }
        self.live, self.candidate = live, candidate
        self._rules = _trial_rules.Rules.build(live, candidate, options)
        self._log = _append_log.AppendLog(path, "trial", "A model trial")
        self._log.add(self._begin)

    def _begin(self, before):
        """Writes the rules once, and checks them when a trial continues."""
        if before:
            self._rules = self._rules.agreed(before[0])
            return []
        return [{**self._rules.values, "time": _append_log.now()}]

    def _managed(self, action: str) -> None:
        """Requires two predictors for the calls that run them."""
        for model in (self.live, self.candidate):
            if isinstance(model, str):
                raise ValueError(
                    f"{model} runs elsewhere. Log its forecasts with record "
                    f"and the outcomes with observe instead of {action}"
                )

    def predict(self, future: DataSource | None = None) -> pd.DataFrame:
        """Forecasts with both models, logs both and returns the live one.

        If the new model fails, the log says so and the live forecast is
        returned as usual.

        Args:
            future: Known inputs for both models, as for their own predict.

        Returns:
            The forecast of the live model.
        """
        self._managed("predict")
        source = None if future is None else read_data(future)
        result = self.live.predict(source)
        candidate, failed = None, None
        try:
            if self.candidate.origin != self.live.origin:
                raise ValueError(
                    f"The new model still forecasts from "
                    f"{tables.short(self.candidate.origin)}. Pass the rows "
                    "it missed to trial.candidate.update"
                )
            candidate = entries.point(self.candidate.predict(source))
        except Exception as error:  # pylint: disable=broad-exception-caught
            failed = f"{type(error).__name__}: {error}"
            warnings.warn(
                f"No forecast from the new model. {failed}", stacklevel=2
            )
        self._issue([entries.pair(entries.point(result), candidate)], failed)
        return result

    def update(self, data: DataSource) -> typing.Self:
        """Passes released outcomes to both models and to the log.

        Args:
            data: New rows, as for update of either model.

        Raises:
            ValueError: The live model refused the rows, or an outcome
                differs from the one in the log. The new model alone can't
                stop an update. Its error becomes a warning.
        """
        self._managed("update")
        rows = read_data(data)
        outcomes = entries.outcome(rows)
        entries.Ledger(self._log.read()).unseen(outcomes)
        self.live.update(rows)
        self._log.add(lambda before: self._news(before, outcomes))
        try:
            self.candidate.update(rows)
        except Exception as error:  # pylint: disable=broad-exception-caught
            warnings.warn(
                "The new model refused these outcomes, and the live one took "
                f"them. Fix it with trial.candidate.update. {error}",
                stacklevel=2,
            )
        return self

    def record(self, live: DataSource, candidate: DataSource) -> None:
        """Logs the forecasts of models that run elsewhere.

        Call it before the outcomes are known. The first forecast for a date
        counts, and an identical one is ignored.

        Args:
            live: Rows of the live model with ds, prediction and, for several
                series, unique_id. With a column origin, the date of the
                forecast, one table can hold many dates.
            candidate: Rows of the new model for the same series and dates.
        """
        self._issue(entries.dates(live, candidate), None)

    def observe(self, data: DataSource) -> None:
        """Logs outcomes for models that run elsewhere.

        Args:
            data: Rows with ds, y and, for several series, unique_id. Rows
                from earlier calls can be repeated. A missing y says that no
                outcome will come, and leaves the row out for both models.
        """
        rows = entries.outcome(data)
        self._log.add(lambda before: self._news(before, rows))

    def _issue(self, dates, failed):
        """Adds forecast dates, marked if their first period has ended."""
        freq = self._rules.values["freq"]

        def build(before):
            ledger = entries.Ledger(before)
            return [
                entries.forecast(rows, freq, failed)
                for rows in dates
                if ledger.is_new(rows)
            ]

        self._log.add(build)

    def _news(self, before, rows):
        """Adds the outcomes that the log doesn't hold yet."""
        fresh = entries.Ledger(before).unseen(rows)
        return [entries.outcomes(fresh)] if len(fresh) else []

    @property
    def forecasts(self) -> pd.DataFrame:
        """Returns every logged forecast with its outcome, if known."""
        rows = entries.Ledger(self._log.read()).results()
        names = [*tables.KEYS, "origin", *entries.SIDES, "actual"]
        return rows[[*names, "time", "late", "failed"]]

    def report(self) -> _trial_report.TrialReport:
        """Says whether to switch, keep the live model or wait."""
        objective = self._rules.objective

        def score(rows):
            board = objective.leaderboard(rows).set_index("model")
            return board[objective.keys[0]]

        return _trial_report.build(entries.Ledger(self._log.read()), score)
