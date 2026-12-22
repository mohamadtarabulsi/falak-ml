# SPDX-License-Identifier: SUL-1.0
"""Update point-forecast ensembles on previously issued, resolved forecasts."""

# Access the managed predictor state without exposing mutable internals.
# pylint: disable=protected-access

import copy
from pathlib import Path

import pandas as pd

from falak_ml.forecast import _live_archive
from falak_ml.forecast import _live_journal as journal
from falak_ml.forecast import _short_series
from falak_ml.forecast import objects
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.predictor import Predictor


class LivePredictor:
    """Track one panel and adapt its point blend across successive releases.

    Each predict call issues all member forecasts and the deployed blend.
    Updates learn from complete issued panels using the predictor's original
    metric and horizon weights. A model that the predictor prefers stays until
    live forecasts show with 90% confidence that a blend is better.
    Overlapping forecast windows count separately.
    """

    def __init__(
        self,
        predictor: Predictor,
        *,
        min_windows: int = 1,
        max_windows: int | None = None,
        ensemble_size: int = 10,
        refit_every: int | None = None,
        seed_validation: bool = False,
    ):
        """Starts a fresh journal without modifying the original predictor.

        Args:
            predictor: A fitted point predictor without calibration evidence.
            min_windows: Complete issued windows needed to change the votes.
            max_windows: Optional cap on the most recent complete windows.
            ensemble_size: Maximum greedy vote count for each new blend.
            refit_every: Retrain members every k successful update calls.
                Otherwise keep fitted parameters and refresh lag state only.
            seed_validation: Retain recent validation windows until new
                complete forecasts replace them. When max_windows is omitted,
                use the number of original validation windows as the cap.
        """
        if not isinstance(predictor, Predictor):
            raise TypeError("Expected a fitted Predictor")
        _short_series.reject(predictor, "LivePredictor")
        if predictor._state.calibration is not None:
            raise ValueError("Adaptive votes cannot reuse calibration evidence")
        self._options = journal.Options(
            min_windows,
            max_windows,
            ensemble_size,
            refit_every,
            seed_validation,
        )
        self._initial = journal.seed(
            predictor._state, predictor.origin, self._options, predictor._config
        )
        self._predictor = copy.copy(predictor)
        self._events = [
            journal.Event(predictor.origin, predictor._state.counts)
        ]

    @property
    def origin(self) -> pd.Timestamp:
        """Return the date of the next forecast."""
        return self._predictor.origin

    @property
    def weights(self) -> dict[str, float]:
        """Return the votes to use for the current forecast."""
        return self._events[-1].weights(self._predictor._state.members)

    @property
    def forecasts(self) -> pd.DataFrame:
        """Return all issued forecasts with actuals as they become available."""
        return journal.forecasts(self._events, self._predictor._state.history)

    @property
    def updates(self) -> pd.DataFrame:
        """Return member weights after each update, with the reason."""
        names = self._predictor._state.members
        return pd.DataFrame(
            [
                (
                    event.origin,
                    name,
                    weight,
                    event.windows,
                    event.refit,
                    event.reason,
                )
                for event in self._events[1:]
                for name, weight in event.weights(names).items()
            ],
            columns=[
                "origin",
                "model",
                "weight",
                "windows",
                "refit",
                "reason",
            ],
        )

    def selection_predictions(self) -> pd.DataFrame:
        """Return member rows for the last vote, empty before the first."""
        return journal.selection(
            self._events,
            self._predictor._state.history,
            self._options,
            self._initial,
        )

    def leaderboard(self) -> pd.DataFrame:
        """Score complete live windows with the original votes."""
        rows = journal.complete(self.forecasts)
        if rows.empty:
            raise ValueError("No complete live forecasts yet")
        return self._predictor._config.objective.leaderboard(rows)

    def predict(self, future: DataSource | None = None) -> pd.DataFrame:
        """Issue one panel of forecasts at the current origin, recording it."""
        event = self._events[-1]
        if event.issued is not None:
            raise ValueError("Forecast already issued at this origin")
        state = self._predictor._state
        source = None if future is None else read_data(future)
        grid = journal.grid(state.history, self.origin, self._predictor._config)
        frames = {}
        for name in state.members:
            frame = state.predict(source, name)
            if not frame[list(grid)].reset_index(drop=True).equals(grid):
                raise ValueError("Mismatched live forecast grid")
            frames[name] = frame
        self._events[-1], blend = event.issue(frames)
        return blend

    def update(self, data: DataSource) -> "LivePredictor":
        """Append contiguous released outcomes and refresh the next votes.

        Updates need not follow a predict call. Skipped forecast origins
        contribute no errors. Supply all configured inputs and training
        weights exactly as for Predictor.update.
        """
        cadence = self._options.refit_every
        refit = bool(cadence and len(self._events) % cadence == 0)
        predictor = copy.copy(self._predictor).update(data, refit=refit)
        journal.grid(
            predictor._state.history, predictor.origin, predictor._config
        )
        event = journal.advance(
            self._events,
            predictor._state.history,
            predictor.origin,
            self._options,
            predictor._config.objective,
            self._initial,
            journal.favorite(predictor._state),
        )
        self._predictor = predictor
        self._events.append(event)
        return self

    @objects.writes
    def save(self, path: str | Path, *, data_only: bool = False) -> None:
        """Save the current predictor, issued forecasts and update decisions."""
        with objects.fallback(self, path, data_only):
            _live_archive.save(
                path, self._predictor, self._options, self._events
            )

    @classmethod
    @objects.reads
    def load(
        cls, path: str | Path, *, checkpoints=(), trusted: bool = False
    ) -> "LivePredictor":
        """Restore a journal and check decisions against outcomes."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        predictor, options, events = _live_archive.load(path, checkpoints)
        result = cls(predictor, **options)
        result._events = events
        return result
