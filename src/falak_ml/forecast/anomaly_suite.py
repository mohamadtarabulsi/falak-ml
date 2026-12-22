# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/ad/anomaly_model/anomaly_model.py (AnomalyModel.score, _fit_scorers)
# Changes: named pandas results, per-scorer calibration, release cutoffs and
# cached forecast context without outcomes.
"""Fit and replay several anomaly detectors on the same forecasts."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast.anomalies import _Cutoff
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.filtering import FilterResult
from falak_ml.forecast.monitor import (
    AnomalyMonitor,
    AnomalyScorer,
    _released,
    _training,
)

__all__ = [
    "AnomalyReplay",
    "AnomalyScorer",
    "AnomalySuite",
    "fit_anomaly_suite",
]


@dataclasses.dataclass(frozen=True, eq=False)
class AnomalyReplay:
    """Results from one rolling forecast or filter pass.

    Attributes:
        scores: Post-fit decisions with scorer names and window lengths.
            For component scores unique_id identifies the affected series.
            Joint scores use the group identifier "joint".
        residuals: Shared post-fit predictions and signed errors, one row per
            released target and series. Excludes pre-fit context.
    """

    scores: pd.DataFrame
    residuals: pd.DataFrame


@dataclasses.dataclass(frozen=True, eq=False)
class AnomalySuite:
    """Calibrated detectors that share a single forecasting recipe."""

    members: tuple[tuple[str, AnomalyMonitor], ...]
    _cached: pd.DataFrame | None = dataclasses.field(repr=False)

    def replay(
        self, data: DataSource, *, as_of: _Cutoff | None = None
    ) -> AnomalyReplay:
        """Replays each required origin once for all configured scorers.

        Args:
            data: Updated panel including the unchanged original history.
            as_of: Exclusive release cutoff. Omit to evaluate retrospectively
                after all observations have been released.

        Returns:
            All decisions and the underlying released point forecasts with
            signed errors. Unreleased windows have missing decisions.
        """
        first = self.members[0][1]
        context = max(member.window for _, member in self.members) - 1
        # pylint: disable-next=protected-access
        rows = first._later(data, as_of, context, cached=self._cached)
        # Share one set of predictions across all scorers. A long table keeps
        # both joint and component-specific outputs without implicit ordering.
        parts = [
            member.detector.score(rows, as_of=as_of).assign(
                scorer=name, window=member.window
            )
            for name, member in self.members
        ]
        later = rows.loc[rows["origin"] >= first.detector.as_of]
        return AnomalyReplay(
            pd.concat(parts, ignore_index=True),
            _released(later.reset_index(drop=True), as_of),
        )

    def score(
        self, data: DataSource, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Runs a replay and returns only its decision table."""
        return self.replay(data, as_of=as_of).scores


def fit_anomaly_suite(
    data: DataSource,
    scorers: abc.Mapping[str, AnomalyScorer],
    *,
    as_of: _Cutoff,
    model: Forecaster | None = None,
    filter_fn: abc.Callable[[pd.DataFrame], FilterResult] | None = None,
    windows: int = 50,
    calibration: int = 20,
    horizon: int = 1,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    max_history: int | None = None,
) -> AnomalySuite:
    """Fits named scorers on one shared backtest of a model or masked filter.

    Args:
        data: Regular long-form panel or CSV including release timestamps.
        scorers: Nonempty mapping from distinct names to detector settings.
        as_of: Exclusive release cutoff for training and calibration.
        model: Forecast callable accepted by run.
        filter_fn: Alternative callable taking a wide masked panel and
            returning a FilterResult on the same grid.
        windows: Number of rolling targets immediately before as_of.
        calibration: Final complete detector windows reserved per scorer.
        horizon: Lead to monitor, advancing one period at a time.
        freq: Calendar alias used by prepare.
        known: Names of released covariates used by model.
        max_history: Optional maximum released history per forecast fit.

    Returns:
        A frozen suite with independent calibration for each detector. Alerts
        are separate decisions without multiplicity adjustment.
    """
    if not isinstance(scorers, abc.Mapping) or not scorers:
        raise ValueError("Supply a nonempty mapping of anomaly scorers")
    if any(not isinstance(name, str) or not name.strip() for name in scorers):
        raise ValueError("Expected nonempty string scorer names")
    if any(not isinstance(x, AnomalyScorer) for x in scorers.values()):
        raise ValueError("Expected an AnomalyScorer for each name")
    training = _training(
        data,
        as_of=as_of,
        model=model,
        filter_fn=filter_fn,
        windows=windows,
        horizon=horizon,
        freq=freq,
        known=known,
        max_history=max_history,
    )
    members = []
    for name, scorer in scorers.items():
        try:
            members.append((name, training.fit(scorer, calibration)))
        except ValueError as error:
            error.add_note(f"While fitting scorer {name!r}")
            raise
    # For lead h, the first h - 1 context dates immediately following fit
    # were never forecast in training. Reuse only the part before fit, then
    # join current labels at replay time in case they arrived late.
    preceding = (
        max(member.window for _, member in members) - training.recipe.horizon
    )
    cached = None
    if preceding > 0:
        rows = training.rows
        dates = rows["ds"].unique()[-preceding:]
        cached = rows.loc[rows["ds"].isin(dates)].drop(
            columns=["actual", "available_at"]
        )
    return AnomalySuite(tuple(members), cached)
