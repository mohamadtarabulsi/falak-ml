# SPDX-License-Identifier: SUL-1.0
"""Inspect released outcomes alongside calibrated anomaly decisions."""

from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import monitor
from falak_ml.forecast.anomalies import _cutoff, _Cutoff
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.detection_metrics import _flags, _indexed
from falak_ml.forecast.diagnostic_plots import _figure, _title
from falak_ml.forecast.incidents import JointDetector
from falak_ml.forecast.window_scores import (
    _releases,
    project_window_scores,
)

_TEAL = "#086F78"
_ORANGE = "#AB4D26"
_INK = "#123450"


def _published(
    labels: pd.DataFrame,
    dates: pd.Series,
    series: str,
    cutoff: pd.Timestamp | None,
) -> np.ndarray:
    """Aligns human annotations to released flags on the target calendar."""
    _indexed(labels)
    _releases(labels)
    if labels["available_at"].isna().any():
        raise ValueError("Every annotation requires available_at")
    relevant = labels.loc[labels["unique_id"] == series]
    if relevant.empty:
        raise ValueError("Expected labels for the selected unique_id")
    if cutoff is not None:
        relevant = relevant.loc[relevant["available_at"] < cutoff]
    flags = relevant.set_index("ds")["is_anomaly"].reindex(dates)
    return np.where(flags.notna(), _flags(flags).astype(float), np.nan)


def _draw(
    observations: pd.DataFrame,
    scores: pd.DataFrame,
    width: int,
    flags: np.ndarray | None,
    scope: str,
) -> Any:
    """Keeps unknown decisions and unreleased outcomes as visible gaps."""
    figure = _figure(3 if flags is not None else 2)
    signal, distance = figure.axes[:2]
    dates = scores["ds"]
    for axis in figure.axes[1:]:
        axis.sharex(signal)
    series = observations["unique_id"].iloc[0]
    _title(signal, f"Forecast and released observations · {series}")
    signal.plot(
        dates, observations["prediction"], "--", color=_INK, label="Forecast"
    )
    signal.plot(
        dates, observations["actual"], ".-", color=_TEAL, label="Actual"
    )
    signal.legend(frameon=False, ncols=2)
    _title(distance, f"{scope} detector · {width}-observation window")
    distance.plot(
        dates, scores["anomaly_score"], ".-", color=_INK, label="Trailing score"
    )
    if width > 1:
        points = project_window_scores(scores, window=width)
        distance.plot(
            dates,
            points["point_score"],
            "--",
            color=_TEAL,
            label="Retrospective mean",
        )
    marked = scores["is_anomaly"].fillna(False)
    distance.scatter(
        dates[marked],
        scores.loc[marked, "anomaly_score"],
        color=_ORANGE,
        marker="D",
        label="Flagged endpoint",
        zorder=3,
    )
    distance.legend(frameon=False, ncols=3)
    if flags is not None:
        decisions = figure.axes[2]
        _title(decisions, f"Published annotations · {series}")
        decisions.scatter(dates, flags, color=_TEAL)
        decisions.set_yticks([0, 1], labels=["Normal", "Anomaly"])
        decisions.set_ylim(-0.3, 1.3)
    for axis in figure.axes[:-1]:
        axis.tick_params(labelbottom=False)
    figure.axes[-1].tick_params(axis="x", labelrotation=25)
    return figure


def plot_anomaly_monitor(
    fitted: monitor.AnomalyMonitor,
    data: DataSource,
    *,
    unique_id: str | None = None,
    as_of: _Cutoff | None = None,
    labels: pd.DataFrame | None = None,
) -> Any:
    """Plots a single monitor replay with its released outcomes and scores.

    Args:
        fitted: A monitor from fit_anomaly_monitor.
        data: Full panel including the unchanged training history.
        unique_id: Observed series to show. Required for multiple series.
            A joint detector's score still represents all fitted series.
        as_of: Exclusive cutoff for outcomes, scores and annotations.
        labels: Optional annotations on the selected series. Supply unique_id,
            ds, boolean is_anomaly and available_at columns.

    Returns:
        A standalone Matplotlib figure. For windows longer than one, the
        dashed score line averages all released windows covering each point.
        Only the original trailing scores determine detector flags.
    """
    if not isinstance(fitted, monitor.AnomalyMonitor):
        raise ValueError("Expected a fitted AnomalyMonitor")
    # Replay just once so randomized forecasts and scores agree exactly.
    # pylint: disable-next=protected-access
    rows = fitted._later(data, as_of, fitted.window - 1)
    names = rows["unique_id"].unique()
    if unique_id is None and len(names) == 1:
        unique_id = names[0]
    if not isinstance(unique_id, str) or unique_id not in names:
        raise ValueError("Choose a unique_id present in the panel")
    cutoff = None if as_of is None else _cutoff(as_of)
    scores = fitted.detector.score(rows, as_of=as_of)
    joint = isinstance(fitted.detector, JointDetector)
    if not joint:
        scores = scores.loc[scores["unique_id"] == unique_id]
    scores = scores.reset_index(drop=True)
    observed = rows.loc[rows["unique_id"] == unique_id].set_index("ds")
    observed = observed.loc[scores["ds"]].reset_index()
    if cutoff is not None:
        observed.loc[observed["available_at"] >= cutoff, "actual"] = np.nan
    flags = None
    if labels is not None:
        flags = _published(labels, scores["ds"], unique_id, cutoff)
    scope = "Joint" if joint else str(unique_id)
    return _draw(observed, scores, fitted.window, flags, scope)
