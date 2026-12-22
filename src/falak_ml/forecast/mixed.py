# SPDX-License-Identifier: SUL-1.0
"""Forecasts across native calendars with shared origins and optional sums."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _output
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import mixed_periods
from falak_ml.forecast import panel
from falak_ml.forecast import runner
from falak_ml.forecast import scoring
from falak_ml.forecast.data import DataSource

_Data = abc.Mapping[str, DataSource]
_Models = Forecasters
_Known = abc.Mapping[str, abc.Sequence[str]]
_Panels = abc.Mapping[str, panel.Panel]


@dataclasses.dataclass(frozen=True, eq=False)
class MixedRun:
    """Backtest, leaderboard and future rows with a frequency column.

    Each row has a freq. Each forecast has both the native model's
    base_prediction and the final prediction used for scoring.
    """

    backtest: pd.DataFrame
    leaderboard: pd.DataFrame
    future: pd.DataFrame

    def at(self, freq: str) -> runner.Run:
        """Returns a regular Run for one of the supplied calendars."""
        if not isinstance(freq, str) or freq not in set(self.future["freq"]):
            raise ValueError("Unknown frequency")

        def select(frame: pd.DataFrame) -> pd.DataFrame:
            rows = frame.loc[frame["freq"] == freq].drop(columns="freq")
            return rows.reset_index(drop=True)

        return runner.Run(
            select(self.backtest), select(self.leaderboard), select(self.future)
        )


def aggregate_periods(
    data: DataSource, *, freq: str, target_freq: str
) -> pd.DataFrame:
    """Sums labeled series over complete, coarser periods.

    Args:
        data: Regular panel accepted by prepare. Dates mark period starts.
        freq: Source frequency, for example "D".
        target_freq: Coarser frequency, for example "MS". All target
            boundaries must coincide with source boundaries.

    Returns:
        A table with unique_id, ds, y and available_at. Each total becomes
        available at the latest publication time of its components.
    """
    return mixed_periods.aggregate(panel.prepare(data, freq=freq), target_freq)


def _prepare(
    data: _Data,
    anchor: str,
    known: _Known | None,
    reconcile: str,
    bottom: str | None,
) -> dict[str, panel.Panel]:
    if not isinstance(data, abc.Mapping) or len(data) < 2:
        raise ValueError("data must map at least two frequencies to tables")
    if not isinstance(anchor, str) or anchor not in data:
        raise ValueError("anchor must be a supplied frequency")
    known = {} if known is None else known
    if not isinstance(known, abc.Mapping) or set(known) - set(data):
        raise ValueError("known must map supplied frequencies to columns")
    if reconcile not in ("none", "ols", "bottom_up"):
        raise ValueError("reconcile must be none, ols or bottom_up")
    if reconcile == "none":
        if bottom is not None:
            raise ValueError("bottom requires reconciliation")
    elif not isinstance(bottom, str) or bottom not in data:
        raise ValueError("bottom must identify a supplied frequency")
    panels = {
        freq: panel.prepare(table, freq=freq, known=known.get(freq, ()))
        for freq, table in data.items()
    }
    if len({dataset.next_date for dataset in panels.values()}) != 1:
        raise ValueError("Calendars need the same first future date")
    if bottom is not None:
        mixed_periods.check_totals(panels, bottom)
    return panels


def _window(
    panels: _Panels,
    lineup: _Models,
    start: pd.Timestamp,
    end: pd.Timestamp,
    max_history: int | None,
    reconcile: str,
    bottom: str | None,
) -> dict[str, pd.DataFrame]:
    dates = {
        freq: mixed_periods.boundaries(start, end, freq) for freq in panels
    }
    grids, raw = {}, {}
    for freq, dataset in panels.items():
        grids[freq], raw[freq] = runner.forecast_window(
            dataset, start, lineup, len(dates[freq]) - 1, max_history
        )
    final = raw
    if bottom is not None:
        try:
            with np.errstate(over="raise", invalid="raise"):
                final = mixed_periods.reconcile(raw, dates, bottom, reconcile)
        except FloatingPointError as error:
            raise ValueError("Reconciliation exceeded numeric range") from error
    return {
        freq: pd.concat(
            [
                grid.assign(
                    model=name,
                    base_prediction=raw[freq][:, index],
                    prediction=final[freq][:, index],
                )
                for index, name in enumerate(lineup)
            ],
            ignore_index=True,
        )
        for freq, grid in grids.items()
    }


def _evaluate(
    dataset: panel.Panel,
    frames: list[pd.DataFrame],
    level: float | None,
    calibration_window: int | None,
) -> runner.Run:
    """Joins truth and calibrates one native calendar after reconciliation."""
    keys = ["unique_id", "ds"]
    outcomes = ["actual", "available_at"]
    truth = dataset.frame.rename(columns={"y": "actual"})
    combined = pd.concat(frames, ignore_index=True).merge(
        truth[keys + outcomes], on=keys, how="left", validate="m:1"
    )
    past = combined["origin"] < dataset.next_date
    if level is not None:
        combined = scoring.intervals(
            combined[past], combined, level=level, window=calibration_window
        )
    history = combined[past].reset_index(drop=True)
    future = combined[~past].drop(columns=outcomes).reset_index(drop=True)
    scores = scoring.scores(history, direction=True)
    board = scores.sort_values("mae", kind="stable", ignore_index=True)
    return runner.Run(history, board, future)


def mixed_run(
    data: _Data,
    models: _Models | None = None,
    *,
    anchor: str,
    horizon: int,
    windows: int,
    step: int | None = None,
    known: _Known | None = None,
    max_history: int | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
    reconcile: str = "none",
    bottom: str | None = None,
) -> MixedRun:
    """Fits and scores native calendars over matching forecast spans.

    Args:
        data: Map from frequency to regular panel with period-start dates.
            All panels must share the same first future date.
        models: Named forecasters as in run. Each model is fitted separately
            for each origin and frequency. Defaults to the standard lineup.
        anchor: Supplied frequency defining the schedule and forecast span.
        horizon: Number of anchor periods forecast at each origin.
        windows: Number of historical origins before the live forecast.
        step: Distance in anchor periods between windows. Defaults to horizon.
        known: Optional map from frequency to future covariate names.
        max_history: Training limit measured in each panel's native periods.
        level: Coverage for intervals calibrated on final errors, or None.
        calibration_window: Optional number of recent released errors to use.
        reconcile: "none" for independent series, "bottom_up" to sum fine
            predictions, or "ols" to reconcile all levels by least squares.
        bottom: Finest supplied frequency for additive reconciliation.
            Other calendars must contain complete totals over the same IDs,
            published no earlier than their components.

    Returns:
        Historical and future rows with separate leaderboards by frequency.
    """
    panels = _prepare(data, anchor, known, reconcile, bottom)
    lineup = _output.lineup(models)
    if level is None and calibration_window is not None:
        raise ValueError("calibration_window requires a level")
    horizon = _validation.positive(horizon, "horizon")
    windows = _validation.positive(windows, "windows")
    origins = _output.schedule(panels[anchor], horizon, windows, step, True)
    frames = {freq: [] for freq in panels}
    for start in origins:
        end = pd.date_range(
            start, periods=horizon + 1, freq=_frequencies.rule(anchor)
        )[-1]
        rows = _window(
            panels, lineup, start, end, max_history, reconcile, bottom
        )
        for freq, frame in rows.items():
            frames[freq].append(frame)
    results = {
        freq: _evaluate(dataset, frames[freq], level, calibration_window)
        for freq, dataset in panels.items()
    }

    def concat(name: str) -> pd.DataFrame:
        return pd.concat(
            [
                getattr(result, name).assign(freq=freq)
                for freq, result in results.items()
            ],
            ignore_index=True,
        )

    return MixedRun(concat("backtest"), concat("leaderboard"), concat("future"))
