# SPDX-License-Identifier: SUL-1.0
"""Selects a daily demand forecast by replaying recent forecast origins."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _pooled
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast.regression import _training

_WEEK = 7
_WIDTH = 4 * _WEEK


def _candidates(windows: features.Array, lead: int) -> features.Array:
    """Computes forecasts from four weeks ending at each simulated cutoff."""
    # The window begins on the same weekday as the first unreleased day.
    weekday = (lead - 1) % _WEEK
    return np.stack(
        (
            np.median(windows[..., -2 * _WEEK :], axis=-1),
            np.mean(windows, axis=-1),
            np.mean(windows[..., weekday::_WEEK], axis=-1),
        ),
        axis=-1,
    )


def _winner(
    past: features.Array, actual: features.Array, lead: int
) -> np.ndarray:
    """Returns the candidate with the smallest mean absolute error."""
    errors = np.abs(_candidates(past, lead) - actual[..., None])
    return np.argmin(errors.mean(axis=-2), axis=-1)


@dataclasses.dataclass(frozen=True)
class _Demand(ForecasterBase):
    """Fits independent local models to nonnegative daily series."""

    lookback: int

    @staticmethod
    def check_frequency(freq: str) -> None:
        """Rejects non-daily data before validating the calendar."""
        if _frequencies.rule(freq) != pd.offsets.Day():
            raise ValueError("Demand forecasts require daily frequency.")

    @staticmethod
    def validate(minimum: float, smallest: int, horizon: int) -> None:
        """Checks demand and the shortest history before fitting."""
        if minimum < 0:
            raise ValueError("Demand must be nonnegative.")
        required = _WIDTH + horizon
        if smallest < required:
            raise ValueError(f"Need at least {required} observations per ID.")

    def _select(self, training: _pooled.Training, lead: int) -> np.ndarray:
        """Scores the latest eligible examples independently for each ID."""
        past = training.origins[:, :-lead]
        actual = training.targets[:, -past.shape[1] :]
        _, keep = training.eligible(lead)
        if keep is None:
            return _winner(
                past[:, -self.lookback :], actual[:, -self.lookback :], lead
            )
        winners = np.empty(len(past), dtype=int)
        for row, mask in enumerate(keep):
            recent = np.flatnonzero(mask)[-self.lookback :]
            if not recent.size:
                raise ValueError(
                    f"Need released examples per series for lead {lead}."
                )
            winners[row] = _winner(past[row, recent], actual[row, recent], lead)
        return winners

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Scores each lead against resolved outcomes at the same lead."""
        self.check_frequency(freq)
        panel = features.aligned_panel(history, future, freq, calendar=False)
        values = panel.targets
        self.validate(values.min(), values.shape[1], panel.horizon)

        windows = np.lib.stride_tricks.sliding_window_view(
            values, _WIDTH, axis=1
        )
        # The candidates only use target windows. Publication times for
        # unrelated columns must not remove otherwise usable examples.
        training = _training(
            history,
            future,
            values,
            windows,
            panel.known[:, : values.shape[1], :0],
            use_known=False,
        )
        rows = np.arange(len(values))
        estimates = np.empty((len(values), panel.horizon))
        for lead in range(1, panel.horizon + 1):
            best = self._select(training, lead)
            estimates[:, lead - 1] = _candidates(windows[:, -1], lead)[
                rows, best
            ]
        panel.keys["prediction"] = estimates.ravel()
        return panel.keys.sort_index()


def demand_model(*, lookback: int = 84) -> _Demand:
    """Builds an adaptive forecast for daily nonnegative counts.

    Each series and lead uses the candidate with the lowest recent mean
    absolute error. The 14-day median, 28-day mean and mean of the last
    four matching weekdays break ties in that order. Each forecast uses
    only released targets and ignores additional covariates. Each lead
    needs at least one historical window per series whose targets were
    released before its simulated origin. For direct calls use
    Panel.window(..., include_releases=True).

    Args:
        lookback: Maximum number of resolved errors to score per candidate.

    Returns:
        A forecast callable for daily panels. It needs at least 28 plus the
        number of future steps per series, including any reporting delay.

    Raises:
        ValueError: If lookback is not a positive integer.
    """
    if (
        isinstance(lookback, bool)
        or not isinstance(lookback, int)
        or lookback < 1
    ):
        raise ValueError("lookback must be a positive integer.")
    return _Demand(lookback)
