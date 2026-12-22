# SPDX-License-Identifier: SUL-1.0
"""Validate training panels and report explicit changes to their scope."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import resampling
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _normalize
from falak_ml.forecast.resampling import _AGGREGATE

_KEYS = ["unique_id", "ds"]
_TARGET = {*_KEYS, "y", "available_at"}


@dataclasses.dataclass(frozen=True, eq=False)
class PreparedHistory:
    """A checked panel and an account of series selection before fitting.

    Attributes:
        data: Long observations sorted by string ID and UTC timestamp. Each
            row includes the release time for its target.
        freq: The output frequency to pass to Predictor.
        report: Input count, leading blanks removed, eligible periods,
            retained count and disposition for every original series.
    """

    data: pd.DataFrame
    freq: str
    report: pd.DataFrame


def _observations(data, trim):
    """Converts keys and targets while keeping covariates on the same rows."""
    raw = read_data(data).reset_index(drop=True).copy()
    canonical = _normalize(raw, ())
    if canonical.duplicated(_KEYS).any():
        raise _calendar_errors.repeated(canonical)
    raw[canonical.columns] = canonical
    raw = raw.sort_values(_KEYS, ignore_index=True)
    counts = raw.groupby("unique_id").size()
    if trim:
        started = raw["y"].notna().groupby(raw["unique_id"]).cummax()
        raw = raw.loc[started].reset_index(drop=True)
    if raw["y"].isna().any():
        raise ValueError(
            "Expected complete training targets. Split future rows first "
            "or use trim_leading=True for blanks before the first target."
        )
    if raw.empty:
        raise ValueError("No series with observed targets")
    report = counts.to_frame("input_rows")
    report["trimmed"] = counts - raw.groupby("unique_id").size().reindex(
        counts.index, fill_value=0
    )
    return raw, report


def _infer(frame):
    """Uses one long series as a proposal, checked later against every ID."""
    counts = frame.groupby("unique_id").size()
    dates = frame.loc[frame["unique_id"] == counts.idxmax(), "ds"]
    inferred = _frequencies.infer(dates) if len(dates) >= 3 else None
    if inferred is None:
        raise ValueError(
            "Cannot infer frequency. Set freq explicitly and supply "
            "regular observations."
        )
    return inferred


def _aggregate(frame, freq, to, method):
    """Reduces complete nested periods independently for unequal starts."""
    if set(frame.columns).difference(_TARGET):
        raise ValueError(
            "Aggregation requires target-only data. Join covariates "
            "and their release times on the output calendar."
        )
    if not isinstance(method, str) or method not in _AGGREGATE:
        raise ValueError("Expected an aggregation method")
    parts = [
        resampling.resample(group, freq=freq, to=to, method=method).to_frame()
        for _, group in frame.groupby("unique_id")
    ]
    return pd.concat(parts, ignore_index=True)


def prepare_history(
    data: DataSource,
    *,
    freq: str | None = None,
    min_history: int = 1,
    trim_leading: bool = False,
    to: str | None = None,
    method: str = "sum",
) -> PreparedHistory:
    """Prepares regular histories without imputing or moving releases earlier.

    Args:
        data: Long training observations with ds, y and optional unique_id,
            available_at or additional covariates. Exclude held-out rows.
        freq: Source frequency. By default infer from the longest series
            and require the same calendar for every retained series.
        min_history: Keep series with at least this many output periods.
        trim_leading: Remove blank targets before a series starts. This
            discards a series with no observed targets.
        to: Coarser frequency for target-only data in complete periods.
        method: Reduction when to is set. One of sum, mean, min, max,
            first or last.

    Returns:
        A prepared history with an audit table covering all input IDs.

    Raises:
        ValueError: For invalid inputs, gaps, different final dates, no
            eligible series, incomplete bins or ambiguous frequency.
    """
    minimum = _validation.positive(min_history, "min_history")
    if not isinstance(trim_leading, bool):
        raise ValueError("trim_leading must be boolean")
    if to is None and (not isinstance(method, str) or method != "sum"):
        raise ValueError("Set to when choosing an aggregation method")
    frame, report = _observations(data, trim_leading)
    if freq is None:
        freq = _infer(frame)
    if to is not None:
        frame = _aggregate(frame, freq, to, method)
        freq = to
    counts = frame.groupby("unique_id").size()
    report["periods"] = counts.reindex(report.index, fill_value=0)
    keep = report["periods"] >= minimum
    report["retained"] = report["periods"].where(keep, 0)
    report["status"] = "kept"
    report.loc[~keep, "status"] = "too_short"
    report.loc[report["periods"] == 0, "status"] = "empty"
    if not keep.any():
        raise ValueError("No series satisfies min_history")
    frame = frame.loc[frame["unique_id"].isin(report.index[keep])]
    frame = frame.reset_index(drop=True)
    checked = panel.prepare(frame, freq=freq, allow_unequal_starts=True).frame
    extras = [name for name in frame if name not in _TARGET]
    checked[extras] = frame[extras]
    return PreparedHistory(checked, freq, report.reset_index())
