# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/ad/utils.py (_max_pooling)
# Changes: pool nullable labels on a calendar, preserve incomplete windows,
# apply publication cutoffs and report incident coverage and alert delays.
"""Grade trailing anomaly windows and measure time to first alert."""

import collections
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast.anomalies import _cutoff, _Cutoff
from falak_ml.forecast.anomaly_scoring import (
    AnomalyCurves,
    anomaly_curves,
)
from falak_ml.forecast.detection_metrics import (
    _flags,
    _indexed,
    detection_scores,
)
from falak_ml.forecast.panel import _calendar
from falak_ml.forecast.window_scores import _numeric, _releases

_KEYS = ["unique_id", "ds"]
_DETAILS = [
    "unique_id",
    "start",
    "end",
    "length",
    "n_windows",
    "n_decisions",
    "n_alerts",
    "covered",
    "first_alert_ds",
    "first_alert_at",
    "delay",
]


@dataclasses.dataclass(frozen=True, eq=False)
class AlertReport:
    """Window-level metrics and combined alerts covering reviewed incidents."""

    windows: pd.DataFrame
    scores: pd.DataFrame
    incidents: pd.DataFrame
    curves: AnomalyCurves | None


def _max_pooling(series: pd.Series, window: int) -> pd.Series:
    """Return true when a complete reviewed window contains an incident."""
    if window == 1:
        return series
    if window > len(series):
        return pd.Series(pd.NA, index=series.index, dtype="boolean")
    return (
        series.astype(float)
        .rolling(window=window, min_periods=window)
        .max()
        .astype("boolean")
    )


def _released(frame, cutoff, *, checks=False, score=None):
    """Mask late reviews and abstentions without compressing the calendar."""
    _indexed(frame)
    flags = ["is_anomaly"]
    if checks:
        flags.extend(
            name
            for name in frame
            if isinstance(name, str) and name.startswith("flag_")
        )
    if score is not None and (
        not isinstance(score, str)
        or score not in frame
        or score in (*flags, *_KEYS, "available_at")
    ):
        raise ValueError("Expected a numeric score column")
    columns = [*flags] if score is None else [*flags, score]
    timing = checks or cutoff is not None or "available_at" in frame
    if timing:
        _releases(frame)
    if cutoff is not None:
        frame = frame.loc[frame["ds"] < cutoff]
    result = frame[_KEYS].reset_index(drop=True)
    frame = frame.reset_index(drop=True)
    known = pd.Series(True, index=frame.index)
    if timing:
        times = frame["available_at"]
        if (times.isna() & frame[columns].notna().any(axis=1)).any():
            raise ValueError("Missing available_at for an observed value")
        if cutoff is not None:
            known = times < cutoff
        result["available_at"] = times.where(known)
    for name in flags:
        _flags(frame.loc[known, name])
        result[name] = frame[name].where(known).astype("boolean")
    if score is not None:
        valid = known & frame[score].notna()
        scores = np.full(len(frame), np.nan)
        scores[valid.to_numpy()] = _numeric(frame.loc[valid, score])
        result[score] = scores
    return result.sort_values(_KEYS, ignore_index=True)


def _counts(mask, starts, stops):
    """Count eligible endpoints in each half-open range."""
    cumulative = np.cumsum(np.r_[0, mask])
    return cumulative[stops] - cumulative[starts]


def _first_alerts(mask, times, starts, stops):
    """Find earliest publication per incident in one pass over endpoints."""
    candidates = collections.deque()
    right = 0
    for start, stop in zip(starts, stops):
        while candidates and candidates[0] < start:
            candidates.popleft()
        for endpoint in range(max(right, start), stop):
            if mask[endpoint]:
                while candidates and times[candidates[-1]] > times[endpoint]:
                    candidates.pop()
                candidates.append(endpoint)
        right = stop
        yield candidates[0] if candidates else None


def _incidents(rows, labels, reviewed, window):
    """Find runs of positive reviews and overlapping, graded alert windows."""
    boundaries = np.diff(np.r_[0, _flags(labels), 0])
    starts = np.flatnonzero(boundaries == 1)
    ends = np.flatnonzero(boundaries == -1) - 1
    stops = np.minimum(ends + window, len(rows))
    decisions = reviewed & rows["is_anomaly"].notna().to_numpy()
    alerts = decisions & _flags(rows["is_anomaly"])
    times = rows["available_at"].array
    dates = rows["ds"].array
    windows = _counts(reviewed, starts, stops)
    graded = _counts(decisions, starts, stops)
    totals = _counts(alerts, starts, stops)
    first = _first_alerts(alerts, times, starts, stops)
    uid = rows["unique_id"].iloc[0]
    for i, key in enumerate(first):
        start, end = starts[i], ends[i]
        release = pd.NaT if key is None else times[key]
        yield (
            uid,
            dates[start],
            dates[end],
            end - start + 1,
            windows[i],
            graded[i],
            totals[i],
            key is not None,
            pd.NaT if key is None else dates[key],
            release,
            release - dates[start],
        )


def _align(decisions, annotations, window, freq):
    """Align external reviews to each detector's actual schedule."""
    if window > len(decisions):
        raise ValueError("Expected at least one complete window of checks")
    targets = _indexed(annotations)["is_anomaly"]
    keys = pd.MultiIndex.from_frame(decisions[_KEYS])
    if len(targets) and not keys.isin(targets.index).any():
        raise ValueError("No labels match the checked series and dates")
    truth = targets.reindex(keys).reset_index(drop=True)
    windows = []
    incidents = []
    complete = False
    for _, rows in decisions.groupby("unique_id", observed=True, sort=False):
        dates = pd.DatetimeIndex(rows["ds"]).as_unit("ns")
        if not dates.equals(_calendar(dates[0], len(rows), freq)):
            raise ValueError("Expected one check per scheduled date")
        complete |= len(rows) >= window
        labels = truth.loc[rows.index]
        pooled = _max_pooling(labels, window)
        windows.append(
            rows[_KEYS].assign(
                window_start=rows["ds"].shift(min(window, len(rows) + 1) - 1),
                is_anomaly=pooled,
            )
        )
        incidents.extend(
            _incidents(rows, labels, pooled.notna().to_numpy(), window)
        )
    if not complete:
        raise ValueError("Expected at least one complete window of checks")
    return pd.concat(windows, ignore_index=True), pd.DataFrame(
        incidents, columns=_DETAILS
    )


def evaluate_alerts(
    checks: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    window: int = 1,
    freq: str = "D",
    as_of: _Cutoff | None = None,
    score: str | None = None,
) -> AlertReport:
    """Evaluate trailing alerts against dated, independently reviewed events.

    Args:
        checks: One row per unique_id and scheduled ds, with a boolean
            is_anomaly and the decision release time in available_at. Keep
            abstentions as rows with missing decisions. Optional flag_*
            columns identify additional detector votes.
        labels: Per-date boolean is_anomaly by unique_id and ds. Include
            available_at for reviews when using as_of. Dates outside each
            checked calendar are ignored.
        window: Number of scheduled observations in each trailing window.
        freq: Pandas frequency of the detector calendar.
        as_of: Exclusive cutoff for checks and independent reviews.
        score: Optional numeric column of checks for ranking curves, with
            larger values indicating more anomalous windows.

    Returns:
        The aligned trailing labels, pooled metrics by detector, reviewed
        incident runs with notification delays for combined decisions and
        optional ranking curves. Incomplete windows remain ungraded. A
        single alert can cover several incidents within its window.

    Raises:
        ValueError: Invalid flags, schedule, releases or labels, no complete
            window of checks, or a requested curve without both classes.
    """
    window = _validation.positive(window, "window")
    cutoff = None if as_of is None else _cutoff(as_of)
    decisions = _released(checks, cutoff, checks=True, score=score)
    annotations = _released(labels, cutoff)
    windows, incidents = _align(decisions, annotations, window, freq)
    scores = detection_scores(decisions, windows)
    curves = (
        None
        if score is None
        else anomaly_curves(decisions, windows, score=score)
    )
    return AlertReport(windows, scores, incidents, curves)
