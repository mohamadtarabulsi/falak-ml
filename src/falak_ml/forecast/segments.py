# SPDX-License-Identifier: SUL-1.0
"""Measures panel coverage and separates forecast histories at outages."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _gaps_grid
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.gaps import GapPanel
from falak_ml.forecast.panel import _calendar, _normalize

_KEYS = ["unique_id", "ds"]


def _mask(history: pd.DataFrame) -> np.ndarray:
    """Reads the ID-major dense calendar as a missingness matrix."""
    return (
        history["y"]
        .isna()
        .to_numpy()
        .reshape(history["unique_id"].nunique(), -1)
    )


def gap_summary(
    data: DataSource,
    *,
    freq: str = "D",
    end: str | pd.Timestamp | None = None,
    max_cells: int = 2_000_000,
) -> pd.DataFrame:
    """Measures missing targets per series on the shared historical calendar.

    Args:
        data: A read_data source with ds, y and optional unique_id.
        freq: Positive pandas frequency in UTC.
        end: Last expected period, defaulting to the latest real target.
        max_cells: Limit on expanded ID and date pairs including future rows.

    Returns:
        One row per ID with the first and last observed dates, expected,
        observed and missing counts, missing ratio, longest consecutive gap
        and counts by reason from inspect_gaps. Leading and trailing gaps
        count toward both the ratio and longest gap.

    Raises:
        ValueError: For invalid inputs or excessive calendar size.
    """
    grid = _gaps_grid.build(data, freq, (), end, max_cells)
    missing = _mask(grid.history)
    dates = grid.history.dropna(subset="y").groupby("unique_id")["ds"]
    result = dates.agg(first="min", last="max", observed="size")
    result["expected"] = missing.shape[1]
    result["missing"] = result["expected"] - result["observed"]
    result["missing_ratio"] = result["missing"] / result["expected"]
    steps = np.arange(missing.shape[1])
    last = np.maximum.accumulate(np.where(missing, -1, steps), axis=1)
    result["longest_gap"] = (steps - last).max(axis=1)
    for reason in ("late_start", "absent", "blank", "early_end"):
        counts = grid.gaps.loc[grid.gaps["reason"] == reason, "unique_id"]
        result[reason] = counts.value_counts().reindex(
            result.index, fill_value=0
        )
    return result.reset_index()


def _runs(flags: np.ndarray) -> np.ndarray:
    """Returns half-open bounds of consecutive true values."""
    edges = np.diff(flags, prepend=False, append=False)
    return np.flatnonzero(edges).reshape(-1, 2)


def _bounds(missing: np.ndarray, threshold: int, mode: str) -> np.ndarray:
    """Finds segments with a complete observation at each boundary."""
    complete = np.flatnonzero(~missing.any(axis=0))
    if complete.size == 0:
        raise ValueError("No date has an observed target for every series")
    outage = missing.any(axis=0) if mode == "any" else missing.all(axis=0)
    runs = _runs(outage)
    breaks = runs[runs[:, 1] - runs[:, 0] >= threshold]
    cuts = np.searchsorted(complete, breaks[:, 0])
    # Several outages can separate the same two complete dates.
    cuts = np.unique(np.r_[0, cuts, len(complete)])
    return np.column_stack((complete[cuts[:-1]], complete[cuts[1:] - 1] + 1))


def _interpolate(
    rows: pd.DataFrame,
    gaps: pd.DataFrame,
    retained: np.ndarray,
    limit: int,
) -> pd.DataFrame:
    """Fills interior gaps by period and records the two observed donors."""
    values = rows["y"].to_numpy()
    # Every retained block starts and ends with a complete date. Runs
    # therefore never span a cut or cross from one ID into the next.
    missing = np.isnan(values[: len(retained)]) & retained
    positions = np.flatnonzero(missing)
    runs = _runs(missing)
    lengths = runs[:, 1] - runs[:, 0]
    if (lengths > limit).any():
        raise ValueError("A retained gap exceeds max_gap")
    left = np.repeat(runs[:, 0] - 1, lengths)
    right = np.repeat(runs[:, 1], lengths)
    weight = (positions - left) / (right - left)
    # A weighted sum avoids overflowing the difference between opposing
    # extremes. Clamp rounding at the largest representable number.
    low, high = values[left], values[right]
    with np.errstate(over="ignore"):
        filled = (1 - weight) * low + weight * high
    filled = np.clip(filled, np.minimum(low, high), np.maximum(low, high))
    audit = gaps.loc[positions].copy()
    for name, sources in (("left", left), ("right", right)):
        for field in ("ds", "available_at"):
            audit[f"{name}_{field}"] = rows[field].to_numpy()[sources]
    audit["filled_y"] = filled
    releases = rows["available_at"].to_numpy()
    audit["available_at"] = np.maximum.reduce(
        (releases[left], releases[right], releases[positions])
    )
    rows.loc[positions, "y"] = filled
    rows.loc[positions, "available_at"] = audit["available_at"]
    return audit


def _panels(
    rows: pd.DataFrame,
    audit: pd.DataFrame,
    grid: _gaps_grid.Grid,
    bounds: np.ndarray,
    freq: str,
    known: tuple[str, ...],
) -> abc.Iterator[GapPanel]:
    """Materializes one panel at a time, including optional feature rows."""
    missing = _mask(grid.history)
    indices = np.arange(missing.size).reshape(missing.shape)
    following = np.r_[bounds[1:, 0], missing.shape[1]]
    for (start, stop), next_start in zip(bounds, following, strict=True):
        selected = indices[:, start:stop]
        replacements = selected[missing[:, start:stop]]
        frame = rows.iloc[selected.ravel()]
        calendar = _calendar(frame["ds"].iloc[0], stop - start + 1, freq)
        if known:
            extra = indices[:, stop:next_start].ravel()
            if stop == bounds[-1, 1]:
                extra = np.r_[extra, np.arange(missing.size, len(rows))]
            future = rows.iloc[extra].dropna(subset="known_at")
            future = future.assign(y=np.nan, available_at=pd.NaT)
            frame = pd.concat([frame, future]).sort_values(_KEYS)
        yield GapPanel(
            calendar[:-1],
            calendar[-1],
            freq,
            known,
            frame.reset_index(drop=True),
            audit.loc[replacements].reset_index(drop=True),
        )


def split_gaps(
    data: DataSource,
    *,
    min_gap_size: int = 1,
    mode: str = "any",
    max_gap: int | None = None,
    freq: str = "D",
    end: str | pd.Timestamp | None = None,
    known: abc.Sequence[str] = (),
    max_cells: int = 2_000_000,
) -> abc.Iterator[GapPanel]:
    """Separates outages and interpolates bounded gaps within each segment.

    Args:
        data: A read_data source with ds, y and optional unique_id and
            available_at. Each series needs at least one real target.
        min_gap_size: Positive number of consecutive outage dates that
            triggers a split. The default splits on every outage.
        mode: A date is an outage when "any" or "all" series lack targets.
        max_gap: Positive limit on consecutive interpolated periods per
            series. Defaults to min_gap_size minus one.
        freq: Positive pandas frequency in UTC.
        end: Last expected period, defaulting to the latest real target.
        known: Numeric features with known_at timestamps. Feature values
            are required on every retained date and are never interpolated.
        max_cells: Limit on expanded ID and date pairs including future rows.

    Returns:
        An iterator of GapPanel objects in chronological order. Each
        segment starts and ends on dates observed for every ID. Spans
        without a complete date are skipped. Interpolation uses calendar
        steps and waits for publication of both donors and the absence.
        Use the panel's run or backtest method to score real targets only.

    Raises:
        ValueError: For invalid data, dates or limits, no complete dates,
            a retained gap exceeding max_gap or missing retained features.
    """
    threshold = _validation.positive(min_gap_size, "min_gap_size")
    limit = (
        threshold - 1
        if max_gap is None
        else _validation.positive(max_gap, "max_gap")
    )
    if not isinstance(mode, str) or mode not in ("any", "all"):
        raise ValueError("mode must be 'any' or 'all'")
    if isinstance(known, str) or not isinstance(known, abc.Sequence):
        raise ValueError("known must be a sequence of column names")
    source = read_data(data).reset_index(drop=True)
    grid = _gaps_grid.build(source, freq, (), end, max_cells)
    missing = _mask(grid.history)
    bounds = _bounds(missing, threshold, mode)
    changes = np.zeros(missing.shape[1] + 1, dtype=int)
    changes[bounds[:, 0]] = 1
    changes[bounds[:, 1]] = -1
    retained = np.tile(np.cumsum(changes[:-1]) > 0, missing.shape[0])
    rows = pd.concat([grid.history, grid.future], ignore_index=True)
    if known:
        features = _normalize(source, tuple(known)).drop(columns="y")
        rows = rows.merge(features, on=_KEYS, how="left")
        if rows.loc[np.flatnonzero(retained), "known_at"].isna().any():
            raise ValueError("Provide known covariates on all retained dates")
    audit = _interpolate(rows, grid.gaps, retained, limit)
    return _panels(rows, audit, grid, bounds, freq, tuple(known))
