# SPDX-License-Identifier: SUL-1.0
"""Predicts when something happens, such as a failure or a cancellation."""

from collections import abc
import dataclasses
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import data as sources
from falak_ml.forecast import objects
from falak_ml.survival import _clocks
from falak_ml.survival import _curves
from falak_ml.survival import _fitting
from falak_ml.survival import _reading
from falak_ml.survival import _scores
from falak_ml.survival import _survival_reports
from falak_ml.survival import _wording
from falak_ml.survival import catalog
from falak_ml.tables import _columns
from falak_ml.tables import _training

_BATCH = 10_000


class SurvivalPredictor:
    """Compares models on held-out rows and predicts with the best mix.

    Each row is one customer, machine or other case, with the time it was
    watched and whether the event has happened. Rows in which it has not
    happened yet also count, for as long as they were watched.
    """

    check_task = "survival"  # The checks that checks.check_model runs.

    def __init__(
        self,
        duration: str | None = None,
        event: str | None = None,
        *,
        happened: Any = None,
        start: str | None = None,
        end: str | None = None,
        as_of: Any = None,
        entry: Any = None,
        unit: str | None = None,
        group: str | None = None,
        roles: abc.Mapping[str, str] | None = None,
    ):
        """Names the columns that say when rows began and ended.

        Pass duration and event, or start and end.

        Args:
            duration: Column with the time until the event, or the time
                watched so far if it hasn't happened.
            event: Column that says whether it happened, as true or false,
                1 or 0, or yes or no. With start and end, it is needed only
                if a row can have an end date for another reason.
            happened: Value or values of the event column that mean it
                happened, such as "closed". Other values count as not yet.
            start: Column with the date at which the time starts to count.
            end: Column with the date of the event, empty if it hasn't
                happened.
            as_of: Last date the file covers, or a column with one per row.
                Defaults to the latest date in start and end.
            entry: When a row came under observation, if that was later than
                its start. A column in the unit of duration, or a column of
                dates or a single date if start is set.
            unit: hours, days, weeks, months or years. With start, dates are
                counted in it, by default in days. With duration, it only
                names the unit in the report.
            group: Column whose rows belong together. No group is split
                between training and test rows. It isn't used as an input.
            roles: How to read chosen columns instead of detecting it, as
                number, category, date, text or ignored.
        """
        self._clock = _clocks.choose(
            duration, event, happened, start, end, as_of, entry, unit
        )
        self._group = group
        self._roles = dict(roles or {})
        self._fit: _fitting.Fitted | None = None

    @property
    def _fitted(self) -> _fitting.Fitted:
        if self._fit is None:
            raise ValueError("Call fit first")
        return self._fit

    def _read(self, data: sources.DataSource) -> pd.DataFrame:
        return _columns.convert(sources.read_data(data))

    def fit(
        self,
        data: sources.DataSource,
        models: abc.Iterable[str] | abc.Mapping[str, Any] | None = None,
        *,
        folds: int = 5,
        time_limit: float | None = None,
        n_jobs: int | None = -1,
    ) -> "SurvivalPredictor":
        """Trains each model on several splits and chooses their mix.

        With start dates, each model is tested on rows that started later
        than those it was trained on. Otherwise rows are split at random.

        Args:
            data: Table or file with one row per customer, machine or case.
            models: Names from models(), or a mapping of names to your own.
                A classifier with predict_proba learns the chance of the
                event period by period. An object with fit(inputs, durations,
                events) and predict_survival(inputs, times) is used as it is.
            folds: Number of test blocks.
            time_limit: Seconds after which no further model is started.
            n_jobs: Folds to train at once, or -1 for one per processor.

        Returns:
            This predictor. A failed fit keeps the previous one.
        """
        frame = self._read(data).reset_index(drop=True)
        _reading.require(frame, [self._group])
        clock = self._clock
        if isinstance(clock, _clocks.Dates):
            clock = clock.covering(frame)
        self._fit = _fitting.learn(
            _fitting.Request(
                clock=clock,
                group=self._group,
                roles=self._roles,
                lineup=catalog.lineup(models),
                folds=folds,
                time_limit=time_limit,
                jobs=n_jobs,
            ),
            frame,
        )
        return self

    def _predicted(self, frame: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        """Averages the curves of the chosen models over new rows."""
        fitted = self._fitted
        used = [item.name for item in fitted.columns if item.role != "ignored"]
        _reading.require(frame, used)
        outcome = _scores.Outcome(times)
        return _training.average(
            fitted.parts, frame, outcome, fitted.weights
        ).astype(float)

    def checked_times(self, times: abc.Iterable[float] | None) -> np.ndarray:
        """Sorts times and checks them against the longest time watched."""
        chosen = self._fitted.times if times is None else times
        found = np.unique(np.atleast_1d(np.asarray(chosen, float)))
        if found.size == 0 or found[0] <= 0 or np.isnan(found).any():
            raise ValueError("Expected times above zero")
        last, words = self._fitted.grid[-1], self._clock.words
        if found[-1] > last:
            raise ValueError(
                f"No row was watched for longer than {words.time(last)}, so "
                f"nothing is known about {words.time(found[-1])}"
            )
        return found

    def predict_chances(
        self,
        data: sources.DataSource,
        times: abc.Iterable[float] | None = None,
    ) -> pd.DataFrame:
        """Returns the chance that it has happened by each time.

        Args:
            data: Rows with the input columns.
            times: Times since the start, in the unit of the duration. By
                default three round times within the data.

        Returns:
            One column per time.
        """
        asked = self.checked_times(times)
        frame = self._read(data)
        return pd.DataFrame(
            1 - self._predicted(frame, asked), index=frame.index, columns=asked
        )

    def curve(
        self,
        data: sources.DataSource,
        times: abc.Iterable[float] | None = None,
    ) -> pd.DataFrame:
        """Returns the chance that it hasn't happened yet over time.

        Args:
            data: Rows with the input columns.
            times: Times since the start. By default about a hundred.

        Returns:
            One line per time and one column per row, so that plot() draws
            one curve per row.
        """
        last = self._fitted.grid[-1]
        asked = self.checked_times(
            np.linspace(0, last, 101)[1:] if times is None else times
        )
        frame = self._read(data)
        return pd.DataFrame(
            self._predicted(frame, asked).T,
            index=pd.Index(asked, name="time"),
            columns=frame.index,
        )

    def _running(self, frame: pd.DataFrame, as_of: Any):
        """Returns how long rows have run, without rows that have ended."""
        clock = self._fitted.clock
        if as_of is not None:
            if not isinstance(clock, _clocks.Dates):
                raise ValueError("Pass as_of only with a start column")
            clock = dataclasses.replace(clock, as_of=as_of)
        lasted, ended = clock.watched(frame)
        return np.where(ended, np.nan, lasted)

    def predict_time(
        self,
        data: sources.DataSource,
        *,
        from_now: bool = False,
        as_of: Any = None,
    ) -> pd.DataFrame:
        """Returns the typical time until it happens, the median.

        Of many rows like the given one, it happens to half before this time.

        Args:
            data: Rows with the input columns.
            from_now: Whether to count from now instead of from the start,
                given that it hasn't happened so far. The rows then need the
                duration or start column too.
            as_of: Date up to which rows have run, if start is set. Defaults
                to the last date of the training data.

        Returns:
            The typical time, which is empty if it lies beyond the longest
            time watched. later_than then holds that limit.
        """
        frame = self._read(data)
        begun = np.zeros(len(frame))
        if from_now:
            begun = self._running(frame, as_of)
        left, limit = self._from_now(frame, begun, _curves.typical)
        table = pd.DataFrame(
            {"typical": left, "later_than": limit}, index=frame.index
        )
        return table.assign(
            in_words=[
                _wording.sentence(self._clock.words, *pair)
                for pair in table.itertuples(index=False)
            ]
        )

    def remaining(
        self,
        data: sources.DataSource,
        within: abc.Iterable[float] | None = None,
        *,
        as_of: Any = None,
    ) -> pd.DataFrame:
        """Returns the chance that it happens within the next days or months.

        Takes into account that it hasn't happened so far, which the time
        since the start tells.

        Args:
            data: Rows with the input columns and the duration or start.
            within: Times from now, in the unit of the duration.
            as_of: Date up to which rows have run, if start is set. Defaults
                to the last date of the training data.

        Returns:
            One column per time. Rows in which it has already happened are
            empty, and so are times beyond the longest time watched.
        """
        asked, frame = self.checked_times(within), self._read(data)
        begun = self._running(frame, as_of)
        chances = self._from_now(
            frame,
            begun,
            lambda grid, curves, so_far: [
                _curves.chance_left(grid, curves, so_far, time)
                for time in asked
            ],
        )
        table = pd.DataFrame(chances.T, index=frame.index, columns=asked)
        beyond = np.isfinite(begun) & table.isna().any(axis=1)
        if beyond.any():
            last = self._clock.words.time(self._fitted.grid[-1])
            warnings.warn(
                f"{beyond.sum():,} of {len(table):,} rows reach beyond "
                f"{last}, the longest time watched, so some of their chances "
                "are empty",
                UserWarning,
                stacklevel=2,
            )
        return table

    def _from_now(self, frame, begun: np.ndarray, read) -> np.ndarray:
        """Reads fine curves in batches, as they take up much memory."""
        grid, found = self._fitted.grid, []
        for start in range(0, len(frame), _BATCH):
            part = slice(start, start + _BATCH)
            curves = self._predicted(frame.iloc[part], grid)
            found.append(np.asarray(read(grid, curves, begun[part])))
        return np.concatenate(found, axis=1)

    def leaderboard(self) -> pd.DataFrame:
        """Ranks models by the integrated Brier score on held-out rows.

        It is the average squared error of the predicted chances over time,
        with larger weights for rows still watched to make up for those that
        weren't. Lower is better. concordance is Uno's index, the share of
        pairs of rows put in the right order, where 0.5 is a guess. The row
        named kaplan_meier gives every row the same curve. The ensemble was
        scored with weights chosen on other rows.
        """
        return self._fitted.board.copy()

    def calibration(
        self, times: abc.Iterable[float] | None = None, *, groups: int = 5
    ) -> pd.DataFrame:
        """Compares predicted chances with how often it happened.

        Args:
            times: Times since the start, within the tested time.
            groups: Number of equally large groups, from the lowest to the
                highest predicted chance.

        Returns:
            One row per time and group of held-out rows. happened accounts
            for rows that were still running.
        """
        fitted, asked = self._fitted, self.checked_times(times)
        if asked[-1] > fitted.outcome.times[-1]:
            limit = self._clock.words.time(fitted.outcome.times[-1])
            raise ValueError(f"Chances were tested only up to {limit}")
        if not 1 <= groups <= len(fitted.rows):
            raise ValueError("Expected between one group and one per row")
        return _survival_reports.calibration(
            fitted.rows, fitted.outcome, fitted.curves, asked, groups
        )

    def importance(self) -> pd.DataFrame:
        """Ranks inputs by how much shuffling each one hurts the score.

        Up to 1,000 rows are judged by models that were not trained on them.
        Inputs that repeat each other share their importance. A value near
        zero means that the models do about as well without the input.

        Returns:
            One row per input with the average rise of the integrated Brier
            score and its lowest and highest value over three shuffles.
        """
        return self._fitted.importance.copy()

    def risk_factors(self) -> pd.DataFrame:
        """Shows how the chance moves with the most important inputs.

        Gives the same value to all sampled rows, one value at a time, and
        averages their chances by the middle time of the report. This says
        what the models learned, not what would happen after a change.
        """
        return self._fitted.effects.copy()

    def columns(self) -> pd.DataFrame:
        """Lists how each input was read and what was changed."""
        return pd.DataFrame(map(dataclasses.asdict, self._fitted.columns))

    def report(self) -> str:
        """Explains the result in plain sentences."""
        return _survival_reports.explain(self._fitted, self._clock.words)

    def save(self, path: str | Path) -> None:
        """Stores the fitted predictor with its models in one file."""
        self._fitted  # pylint: disable=pointless-statement
        objects.save_object(self, path)

    @classmethod
    def load(
        cls, path: str | Path, *, trusted: bool = False
    ) -> "SurvivalPredictor":
        """Opens a saved predictor.

        Args:
            path: File written by save.
            trusted: Confirms that you trust whoever wrote the file, as it
                holds Python objects that can run code.
        """
        result = objects.load_object(path, trusted=trusted)
        if not isinstance(result, cls):
            raise ValueError("Expected a saved SurvivalPredictor")
        return result
