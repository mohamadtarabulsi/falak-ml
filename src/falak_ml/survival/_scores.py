# SPDX-License-Identifier: SUL-1.0
"""Scores predicted curves against rows of which many still run."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.survival import _curves
from falak_ml.survival import _ranks

_POINTS = 50
_SHARE = 0.05
_FEWEST = 10


def _tested(rows: np.ndarray) -> float:
    """Returns the latest time that enough rows were watched to test."""
    ends = np.sort(rows[:, _curves.DURATION])[::-1]
    return float(
        ends[min(max(_FEWEST, int(_SHARE * len(ends))), len(ends)) - 1]
    )


def score_times(rows: np.ndarray) -> np.ndarray:
    """Chooses the times at which curves are compared with what happened."""
    last = _tested(rows)
    ends = np.unique(rows[rows[:, _curves.EVENT] > 0, _curves.DURATION])
    ends = ends[(ends > 0) & (ends <= last)]
    if len(ends) < 2:
        raise ValueError(
            "Too few rows were followed for long enough to test a model"
        )
    if len(ends) <= _POINTS:
        return ends
    return np.linspace(0, last, _POINTS + 1)[1:]


def outcomes(
    rows: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Returns what each curve should have been and how much it counts.

    A row whose event has not happened by a time should have a one there and
    a zero afterwards. A row that stopped being watched counts nowhere later.
    Rows still watched get larger weights to make up for it. This is the
    inverse probability of censoring weighting of Graf and others.

    Args:
        rows: Observed rows.
        times: Increasing times.

    Returns:
        Answers and weights with one line per row and one column per time.
        The weights of each column add up to the number of rows entered.
    """
    entry, ends, happened = rows.T[:, :, None]
    lasted = ends > times
    left = (happened > 0) & ~lasted
    after = _curves.still_watched(rows, times, before=False)
    before = _curves.still_watched(rows, ends[:, 0], before=True)[:, None]
    # A row that entered late had already been watched until then.
    begun = _curves.still_watched(rows, entry[:, 0], before=False)[:, None]
    weights = np.zeros(lasted.shape)
    np.divide(begun, after, out=weights, where=lasted)
    np.divide(begun, before, out=weights, where=left)
    return lasted.astype(float), np.where(entry < times, weights, 0.0)


def conditional(
    rows: np.ndarray, times: np.ndarray, curves: np.ndarray
) -> np.ndarray:
    """Divides each curve by its value when the row came under observation."""
    late = rows[:, _curves.ENTRY] > 0
    if not late.any():
        return curves
    curves = curves.copy()
    begun = _curves.interpolate(times, curves[late], rows[late, _curves.ENTRY])
    curves[late] = np.minimum(
        curves[late] / np.maximum(begun, 1e-12)[:, None], 1.0
    )
    return curves


def time_weights(times: np.ndarray) -> np.ndarray:
    """Returns the weight of each time in an average over time."""
    gaps = np.diff(times)
    return (np.append(gaps, 0) + np.append(0, gaps)) / 2 / gaps.sum()


def _errors(
    rows: np.ndarray, times: np.ndarray, curves: np.ndarray
) -> np.ndarray:
    """Returns the part of each row in the Brier score at each time."""
    answers, weights = outcomes(rows, times)
    entered = (rows[:, _curves.ENTRY, None] < times).sum(axis=0)
    gaps = answers - conditional(rows, times, curves)
    return weights * gaps**2 / entered


def brier(
    rows: np.ndarray, times: np.ndarray, curves: np.ndarray
) -> np.ndarray:
    """Returns the Brier score at each time, the average squared error."""
    return _errors(rows, times, curves).sum(axis=0)


def row_losses(
    rows: np.ndarray, times: np.ndarray, curves: np.ndarray
) -> np.ndarray:
    """Returns one loss per row. They average to the integrated Brier score."""
    return len(rows) * _errors(rows, times, curves) @ time_weights(times)


@dataclasses.dataclass(frozen=True, eq=False)
class Outcome:
    """Reads curves at fixed times and scores them.

    Has the methods that tables expect of the answers they compare models on.

    Attributes:
        times: Increasing times after zero.
    """

    times: np.ndarray

    def lessons(self, target: np.ndarray) -> None:
        """Leaves texts to be summed up without the answers.

        Most rows of a table can still wait for their event.
        """

    def predict(self, model, inputs: pd.DataFrame) -> np.ndarray:
        """Returns curves between zero and one that never rise."""
        curves = np.asarray(model.predict_survival(inputs, self.times), float)
        expected = len(inputs), len(self.times)
        if curves.shape != expected:
            raise ValueError(
                "predict_survival must return one line per row and one "
                f"column per time, {expected}, not {curves.shape}"
            )
        if not np.isfinite(curves).all():
            raise ValueError("predict_survival returned missing values")
        curves = np.minimum.accumulate(np.clip(curves, 0, 1), axis=1)
        return curves.astype(np.float32)

    def loss(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """Returns the integrated Brier score."""
        return float(
            brier(actual, self.times, predicted) @ time_weights(self.times)
        )

    def risk(self, predicted: np.ndarray) -> np.ndarray:
        """Orders rows by the time they are expected to last."""
        return -(predicted @ time_weights(np.append(0.0, self.times))[1:])

    def scores(self, actual: np.ndarray, predicted: np.ndarray) -> dict:
        """Returns the score that ranks models, then the order of rows."""
        return {
            "brier": self.loss(actual, predicted),
            "concordance": _ranks.concordance(
                actual, self.risk(predicted), self.times[-1]
            ),
        }
