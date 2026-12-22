# SPDX-License-Identifier: SUL-1.0
"""Combines series alarms and grades decisions at a release cutoff."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast.anomalies import _Cutoff, _cutoff
from falak_ml.forecast.detection import _quorum
from falak_ml.forecast.detection_metrics import (
    _flags,
    _indexed,
    detection_scores,
)
from falak_ml.forecast.scoring import _check


def _visible(
    data: pd.DataFrame, cutoff: pd.Timestamp | None, *, detectors: bool = False
) -> pd.DataFrame:
    """Masks unreleased flags while retaining unresolved scheduled dates."""
    _indexed(data)
    if "available_at" not in data:
        raise ValueError("Missing available_at")
    releases = data["available_at"]
    if releases.dtype.kind != "M" or releases.dt.tz is not None:
        raise ValueError(
            "Expected timezone-naive UTC datetimes in available_at"
        )
    if (releases < data["ds"]).any():
        raise ValueError("available_at precedes ds")
    flags = ["is_anomaly"]
    if detectors:
        flags.extend(
            name
            for name in data
            if isinstance(name, str) and name.startswith("flag_")
        )
    rows = data if cutoff is None else data[data["ds"] < cutoff]
    result = rows.reset_index(drop=True)
    releases = result["available_at"]
    if (releases.isna() & result[flags].notna().any(axis=1)).any():
        raise ValueError("Each explicit flag needs available_at")
    visible = releases.notna()
    if cutoff is not None:
        visible &= releases < cutoff
    result["available_at"] = releases.where(visible)
    for name in flags:
        values = result[name].where(visible)
        _flags(values)
        result[name] = values.astype("boolean")
    return result


def _schedule(rows: pd.DataFrame) -> pd.DataFrame:
    """Validates one common issuance and lead per target across voters."""
    if "origin" not in rows:
        rows = rows.assign(origin=rows["ds"])
    keys = ["ds", "origin"]
    if "horizon" in rows:
        keys.append("horizon")
        lead = rows["horizon"]
        if lead.dtype.kind not in "iu" or (lead < 1).any():
            raise ValueError("Expected positive integer horizons")
    _check(rows, tuple(keys))
    origin = rows["origin"]
    if origin.dtype.kind != "M" or origin.dt.tz is not None:
        raise ValueError("Expected timezone-naive UTC datetimes in origin")
    if (origin > rows["ds"]).any():
        raise ValueError("Forecast origin follows ds")
    dates = rows[keys].drop_duplicates()
    if dates["ds"].duplicated().any():
        raise ValueError("Expected a shared origin and horizon per date")
    return dates.sort_values("ds", ignore_index=True)


def aggregate_alerts(
    checks: pd.DataFrame,
    *,
    series: abc.Sequence[str | int],
    vote: str | int = "majority",
    as_of: _Cutoff | None = None,
) -> pd.DataFrame:
    """Votes across a fixed set of series, including absent voters.

    Args:
        checks: One boolean is_anomaly per unique_id and ds, released at
            available_at. Nulls abstain. Optional origin and horizon columns
            must agree across series for each date.
        series: Expected voters. Do not infer membership from later data.
        vote: Required positive count, "any", "majority" or "all".
        as_of: Exclusive UTC cutoff for dates and component releases.

    Returns:
        One event per checked date with the first decisive available_at.
        A vote remains missing while unseen inputs can change the result.

    Raises:
        ValueError: Invalid voters, thresholds, flags, dates or releases.
    """
    if (
        isinstance(series, str)
        or not isinstance(series, abc.Sequence)
        or not series
    ):
        raise ValueError("Expected a nonempty sequence of series")
    ids = pd.DataFrame({"unique_id": list(series)})
    _check(ids, ("unique_id",))
    if ids["unique_id"].duplicated().any():
        raise ValueError("Duplicate series")
    required = _quorum(vote, len(series))
    rows = _visible(checks, None if as_of is None else _cutoff(as_of))
    if not rows["unique_id"].isin(series).all():
        raise ValueError("Unexpected series outside the voter set")
    dates = _schedule(rows)

    # A quorum of k is impossible after n-k+1 negatives. Count each side
    # in release order so a later vote never postpones the event.
    votes = rows.dropna(subset=["is_anomaly"]).sort_values("available_at")
    rank = votes.groupby(["ds", "is_anomaly"]).cumcount() + 1
    needed = np.where(
        votes["is_anomaly"].to_numpy(dtype=bool),
        required,
        len(series) - required + 1,
    )
    decisions = votes.loc[rank == needed, ["ds", "available_at", "is_anomaly"]]
    return dates.merge(
        decisions, on="ds", how="left", validate="one_to_one"
    ).assign(unique_id="event", n_series=len(series), required=required)


def score_alerts(
    checks: pd.DataFrame, labels: pd.DataFrame, *, as_of: _Cutoff
) -> pd.DataFrame:
    """Scores only released decisions against independently released labels.

    Args:
        checks: Per-series or event decisions. Each flag needs available_at.
        labels: Boolean is_anomaly by ds and unique_id with its own
            available_at. Omit unique_id for an event log.
        as_of: Exclusive UTC cutoff for dates, decisions and annotations.

    Returns:
        The detection_scores table. Pending labels count as unlabeled.
        Pending decisions on released labels count as inconclusive.

    Raises:
        ValueError: Missing releases, invalid flags or ambiguous dates.
    """
    cutoff = _cutoff(as_of)
    decisions = _visible(checks, cutoff, detectors=True)
    if isinstance(labels, pd.DataFrame) and "unique_id" not in labels:
        labels = labels.assign(unique_id="event")
    truth = _visible(labels, cutoff)
    return detection_scores(decisions, truth)
