# SPDX-License-Identifier: SUL-1.0
"""Predicts which of several things happens first, and when."""

from collections import abc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import data as sources
from falak_ml.forecast import objects
from falak_ml.survival import _reading
from falak_ml.survival import survival_predictor

_FEWEST = 5
_BATCH = 5_000
_STEPS = 200
NOT_YET = "not yet"


def shares(curves: np.ndarray) -> np.ndarray:
    """Splits the chance that anything happened between the causes.

    A row can leave for a cause only while no other cause has ended it.
    Within each short step, causes share the events by their rates.

    Args:
        curves: Chance that each cause alone hasn't happened yet, by cause,
            row and increasing time.

    Returns:
        Chance that each cause has happened first by each time.
    """
    kept = -np.log(np.maximum(curves, 1e-12))
    rates = np.diff(kept, axis=2, prepend=0.0)
    total = rates.sum(axis=0)
    left = np.exp(-np.cumsum(total, axis=1))
    before = np.hstack([np.ones((len(left), 1)), left[:, :-1]])
    ended = before - left
    part = np.divide(rates, total, out=np.zeros_like(rates), where=total > 0)
    return np.cumsum(part * ended, axis=2)


class CausePredictor:
    """Fits one SurvivalPredictor per cause and combines their chances.

    Use it if a row can end for several reasons, such as a machine that
    fails, is sold or is scrapped. Treating the other reasons as not yet
    happened would make each chance too high.
    """

    def __init__(
        self,
        duration: str | None = None,
        cause: str | None = None,
        *,
        not_yet: Any = None,
        **options: Any,
    ):
        """Names the column with the cause.

        Args:
            duration: Column with the time until the end, or the time watched
                so far.
            cause: Column with the reason, empty if nothing has happened.
            not_yet: Value or values of that column, besides empty cells,
                that mean nothing has happened, such as "active".
            **options: Any other argument of SurvivalPredictor except
                happened, such as start and end.
        """
        if cause is None or "happened" in options or "event" in options:
            raise ValueError(
                "Name the cause column. Its values say what happened"
            )
        several = pd.api.types.is_list_like(not_yet)
        self._waiting = list(not_yet) if several else [not_yet]
        self._cause = cause
        self._options = options | {"duration": duration, "event": cause}
        self._predictors: dict[Any, survival_predictor.SurvivalPredictor] = {}

    def fit(
        self, data: sources.DataSource, models: Any = None, **options: Any
    ) -> "CausePredictor":
        """Fits each cause, counting other causes as the end of watching.

        Args:
            data: Table or file with one row per customer, machine or case.
            models: Models to compare, as in SurvivalPredictor.fit.
            **options: Any other argument of SurvivalPredictor.fit.

        Returns:
            This predictor. A failed fit keeps the previous one.
        """
        frame = sources.read_data(data)
        _reading.require(frame, [self._cause])
        causes = frame[self._cause]
        given = causes[~_reading.blank(causes) & ~causes.isin(self._waiting)]
        counts = given.value_counts()
        if len(counts) < 2:
            raise ValueError(
                f"{self._cause!r} holds {len(counts)} causes. Use "
                "SurvivalPredictor to predict when one thing happens"
            )
        if counts.min() < _FEWEST:
            rare = counts[counts < _FEWEST].index.tolist()
            raise ValueError(
                f"{rare} happened fewer than {_FEWEST} times. Replace rare "
                "causes by one name, such as other"
            )
        self._predictors = {
            cause: survival_predictor.SurvivalPredictor(
                happened=cause, **self._options
            ).fit(frame, models, **options)
            for cause in counts.index
        }
        return self

    @property
    def _fitted(self) -> dict[Any, survival_predictor.SurvivalPredictor]:
        if not self._predictors:
            raise ValueError("Call fit first")
        return self._predictors

    def predictor(self, cause: Any) -> survival_predictor.SurvivalPredictor:
        """Returns the predictor of one cause.

        Its chances assume that no other cause ends the row first. Use it
        for its risk factors, its calibration and its leaderboard.
        """
        if cause not in self._fitted:
            raise ValueError(f"Expected a cause in {list(self._fitted)}")
        return self._fitted[cause]

    def predict_chances(
        self,
        data: sources.DataSource,
        times: abc.Iterable[float] | None = None,
    ) -> pd.DataFrame:
        """Returns the chance of each cause by each time.

        Args:
            data: Rows with the input columns.
            times: Times since the start, in the unit of the duration. By
                default the usual times of the most common cause.

        Returns:
            One column per time and cause, and one per time for rows in
            which nothing has happened yet. The columns of a time add up to
            one.
        """
        frame = sources.read_data(data)
        models = list(self._fitted.values())
        asked = models[0].checked_times(times)
        grid = np.union1d(np.linspace(0, asked[-1], _STEPS + 1)[1:], asked)
        at = np.searchsorted(grid, asked)
        found = []
        for start in range(0, len(frame), _BATCH):
            part = frame.iloc[start : start + _BATCH]
            curves = [model.curve(part, grid).to_numpy().T for model in models]
            found.append(shares(np.stack(curves))[:, :, at])
        chances = np.concatenate(found, axis=1)
        columns = {}
        for place, time in enumerate(asked):
            for cause, values in zip(self._fitted, chances):
                columns[time, cause] = values[:, place]
            columns[time, NOT_YET] = 1 - chances[:, :, place].sum(axis=0)
        table = pd.DataFrame(columns, index=frame.index)
        table.columns.names = ["time", "cause"]
        return table

    def leaderboard(self) -> pd.DataFrame:
        """Lists the scores of all models, one cause after another."""
        return pd.concat(
            [
                model.leaderboard().assign(cause=cause)
                for cause, model in self._fitted.items()
            ],
            ignore_index=True,
        ).pipe(lambda table: table[["cause", *table.columns.drop("cause")]])

    def report(self) -> str:
        """Explains each cause in plain sentences."""
        listed = ", ".join(map(str, self._fitted))
        parts = [
            f"Predicts which of these happens first, and when: {listed}. Each "
            "part below takes one cause and counts the others as the end of "
            "watching. predict_chances combines them."
        ]
        for cause, model in self._fitted.items():
            parts.append(f"{cause}\n{model.report()}")
        return "\n\n".join(parts)

    def save(self, path: str | Path) -> None:
        """Stores the fitted predictor with its models in one file."""
        self._fitted  # pylint: disable=pointless-statement
        objects.save_object(self, path)

    @classmethod
    def load(
        cls, path: str | Path, *, trusted: bool = False
    ) -> "CausePredictor":
        """Opens a saved predictor.

        Args:
            path: File written by save.
            trusted: Confirms that you trust whoever wrote the file, as it
                holds Python objects that can run code.
        """
        result = objects.load_object(path, trusted=trusted)
        if not isinstance(result, cls):
            raise ValueError("Expected a saved CausePredictor")
        return result
