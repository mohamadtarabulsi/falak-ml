# SPDX-License-Identifier: SUL-1.0
"""Inspects calendar gaps and keeps training fills separate from outcomes."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _gaps_grid
from falak_ml.forecast import _objective
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import runner
from falak_ml.forecast import scoring
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.panel import Panel, _calendar

_Models = Forecasters
_KEYS = ["unique_id", "ds"]


def inspect_gaps(
    data: DataSource,
    *,
    freq: str = "D",
    end: str | pd.Timestamp | None = None,
    max_cells: int = 2_000_000,
) -> pd.DataFrame:
    """Lists missing targets on a shared calendar in ID and date order.

    Args:
        data: Any read_data source with ds, y and optional unique_id and
            available_at. Each series needs at least one target.
        freq: Positive pandas frequency shared by all series.
        end: Last expected historical date, defaulting to the latest
            observed target across series. Later blanks are future rows.
        max_cells: Maximum number of ID and date pairs after expansion,
            including supplied future periods.

    Returns:
        One row per missing target with unique_id, ds and reason. Inside
        a series the reason is absent for a missing row or blank for a
        missing value. Outside its observed range it is late_start or
        early_end.

    Raises:
        ValueError: For invalid inputs, duplicate keys, misaligned dates,
            an end before an observed target or excessive calendar size.
    """
    grid = _gaps_grid.build(data, freq, (), end, max_cells)
    return grid.gaps.reset_index(drop=True)


@dataclasses.dataclass(frozen=True, eq=False)
class GapPanel(Panel):
    """Shares a filled training grid and retains only real evaluation labels.

    Build with prepare_gaps. The inherited window method returns the dense
    training rows available before an origin and the corresponding future.
    Use run, backtest or predict directly on this object.
    """

    _fills: pd.DataFrame = dataclasses.field(repr=False)

    @property
    def filled(self) -> pd.DataFrame:
        """Returns a separate audit table of replacements and their donors."""
        return self._fills.copy()

    @property
    def frame(self) -> pd.DataFrame:
        """Returns only observed targets on the retained calendar."""
        rows = super().frame
        keys = pd.MultiIndex.from_frame(rows[_KEYS])
        filled = pd.MultiIndex.from_frame(self._fills[_KEYS])
        return rows.loc[~keys.isin(filled)].reset_index(drop=True)

    def _evaluate(
        self,
        models: _Models | None,
        horizon: int,
        windows: int,
        step: int | None,
        max_history: int | None,
        level: float | None,
        calibration_window: int | None,
        ensemble: bool,
        select: bool,
        objective: _objective.Objective,
        live: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Excludes artificial outcomes before selection and calibration."""
        if level is None and calibration_window is not None:
            raise ValueError("calibration_window requires a level")
        # The selector joins targets from self.frame. Filled cells therefore
        # have neither actuals nor releases and cannot update candidate losses.
        past, future = runner.evaluate(
            self,
            models,
            horizon,
            _validation.positive(windows, "windows"),
            step,
            max_history,
            None,
            None,
            ensemble,
            select,
            live,
            objective.direction,
            objective.metric,
            objective.direction_penalty,
        )
        past = past.dropna(subset="actual", ignore_index=True)
        if past.empty:
            raise ValueError("No observed targets in the requested windows")
        if level is not None:
            options = {"level": level, "window": calibration_window}
            if live:
                future = scoring.intervals(past, future, **options)
            past = scoring.intervals(past, past, **options)
        return past, future

    def run(
        self,
        models: _Models | None = None,
        *,
        horizon: int,
        windows: int,
        step: int | None = None,
        max_history: int | None = None,
        level: float | None = 0.9,
        calibration_window: int | None = None,
        ensemble: bool = True,
        select: bool = True,
        direction: bool = False,
        metric: _objective.Metric = "mae",
        direction_penalty: float | None = None,
    ) -> runner.Run:
        """Compares forecasts on observed outcomes and predicts the next dates.

        Accepts the same model and evaluation options as forecast.run. The
        calendar and known covariates come from prepare_gaps. Missing targets
        are excluded from automatic selection, calibration and all metrics.
        Raises ValueError if no observed test targets remain.
        """
        objective = _objective.Objective(direction, metric, direction_penalty)
        past, future = self._evaluate(
            models,
            horizon,
            windows,
            step,
            max_history,
            level,
            calibration_window,
            ensemble,
            select,
            objective,
            True,
        )
        board = objective.leaderboard(past)
        return runner.Run(past, board, future)

    def backtest(
        self,
        models: _Models | None = None,
        *,
        horizon: int,
        windows: int,
        step: int | None = None,
        max_history: int | None = None,
        level: float | None = 0.9,
        calibration_window: int | None = None,
        ensemble: bool = False,
        select: bool = False,
        direction: bool = False,
        metric: _objective.Metric = "mae",
        direction_penalty: float | None = None,
    ) -> pd.DataFrame:
        """Scores only real outcomes with the options of forecast.backtest."""
        past, _ = self._evaluate(
            models,
            horizon,
            windows,
            step,
            max_history,
            level,
            calibration_window,
            ensemble,
            select,
            _objective.Objective(direction, metric, direction_penalty),
            False,
        )
        return past

    def predict(
        self,
        models: _Models | None = None,
        *,
        horizon: int,
        max_history: int | None = None,
    ) -> pd.DataFrame:
        """Forecasts the next horizon without requiring historical scores."""
        _, future = runner.evaluate(
            self,
            models,
            horizon,
            0,
            None,
            max_history,
            None,
            None,
            False,
            False,
            True,
        )
        return future


def prepare_gaps(
    data: DataSource,
    *,
    max_gap: int,
    freq: str = "D",
    period: int = 1,
    end: str | pd.Timestamp | None = None,
    known: abc.Sequence[str] = (),
    max_cells: int = 2_000_000,
) -> GapPanel:
    """Fills targets from earlier observations of the same series and phase.

    Args:
        data: Input for inspect_gaps, optionally with known covariates.
        max_gap: Positive limit on consecutive missing periods. Longer
            retained gaps raise an error instead of extending stale values.
        freq: Positive pandas frequency shared by all series.
        period: Seasonal cycle in rows. The default carries the most recent
            observed target. For weekly repeats on daily data use 7.
        end: Last expected historical date, defaulting to the latest real
            target. Later rows with blank y provide future covariates.
        known: Numeric covariates with a known_at timestamp. Provide all
            values explicitly, even on rows with missing targets.
        max_cells: Limit on the expanded calendar, as in inspect_gaps.

    Returns:
        A GapPanel starting at the latest first observation across IDs.
        Every replacement is released no earlier than its donor, the end of
        the missing period and any explicit available_at on the missing row.

    Raises:
        ValueError: For invalid dates, incomplete covariates, missing past
            donors or violations of the specified limits.
    """
    period = _validation.positive(period, "period")
    max_gap = _validation.positive(max_gap, "max_gap")
    grid = _gaps_grid.build(data, freq, known, end, max_cells)
    rows, audit = _gaps_grid.fill(grid, period, max_gap)
    calendar = _calendar(grid.start, rows["ds"].nunique() + 1, freq)
    if known:
        rows = pd.concat([rows, grid.future])
    columns = [*_KEYS, "y", "available_at", *known]
    if known:
        columns.append("known_at")
    return GapPanel(
        calendar[:-1],
        calendar[-1],
        freq,
        tuple(known),
        rows[columns].sort_values(_KEYS, ignore_index=True),
        audit,
    )
