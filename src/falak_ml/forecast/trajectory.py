# SPDX-License-Identifier: SUL-1.0
"""Calibrate and score simultaneous forecast bands over an entire horizon."""

from collections import abc
import dataclasses
import datetime

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _cutoff
from falak_ml.forecast.asymmetric import _history
from falak_ml.forecast.asymmetric import _mean
from falak_ml.forecast.scoring import _errors
from falak_ml.forecast.scoring import _values

_ID = ("model", "unique_id", "origin")


@dataclasses.dataclass(frozen=True)
class _Paths:
    """One record per issue plus row positions in increasing lead order."""

    issues: pd.DataFrame
    positions: np.ndarray

    def retain(self, disjoint: bool) -> np.ndarray:
        """Optionally thin issues using only target dates in issue order."""
        if not isinstance(disjoint, bool):
            raise ValueError("Expected a boolean disjoint setting")
        keep = np.ones(len(self.issues), dtype=bool)
        if disjoint:
            first = self.issues["first"].to_numpy()
            last = self.issues["ds"].to_numpy()
            origins = self.issues["origin"].to_numpy()
            for group in scoring.positions(self.issues, _ID[:2]).values():
                end = None
                for row in group[np.argsort(origins[group])]:
                    if end is None or first[row] > end:
                        end = last[row]
                    else:
                        keep[row] = False
        return keep


def _grid(frame: pd.DataFrame) -> np.ndarray:
    """Returns the ordered horizon labels without filling sparse leads."""
    return np.sort(frame["horizon"].drop_duplicates().to_numpy())


def _paths(frame, leads, *, history):
    """Indexes complete issues and dates each by its final release."""
    rows = frame.reset_index(drop=True)
    codes = rows.groupby(list(_ID), sort=False, observed=True).ngroup()
    horizon = rows["horizon"].to_numpy()
    if rows.empty:
        positions = np.empty((0, len(leads)), dtype=np.intp)
    else:
        if len(leads) == 0 or codes.nunique() * len(leads) != len(rows):
            raise ValueError("Every issue must use the same horizon grid")
        ordered = np.lexsort((horizon, codes.to_numpy()))
        positions = ordered.reshape(-1, len(leads))
        if not np.all(horizon[positions] == leads):
            raise ValueError("Every issue must use the same horizon grid")
    dates = rows["ds"].to_numpy()[positions]
    if np.any(dates[:, 1:] <= dates[:, :-1]):
        raise ValueError("Target dates must increase with the horizon")
    start = positions[:, 0] if len(positions) else np.empty(0, dtype=int)
    issues = rows.iloc[start][list(_ID)].reset_index(drop=True)
    if len(positions):
        issues["first"] = dates[:, 0]
        issues["ds"] = dates[:, -1]
    else:
        issues["first"] = issues["ds"] = rows["ds"]
    if history:
        releases = rows["available_at"].to_numpy()[positions]
        issues["available_at"] = (
            releases.max(axis=1) if len(positions) else rows["available_at"]
        )
    # Each issue contributes exactly one score to the conformal rank.
    issues["horizon"] = 1
    issues["prediction"] = 0.0
    return _Paths(issues, positions)


def _scale(leads, horizon_scale):
    """Applies a fixed positive policy indexed by one-based lead."""
    if horizon_scale is None:
        return np.ones(len(leads))
    if (
        not isinstance(horizon_scale, abc.Sized)
        or np.ndim(horizon_scale) != 1
        or len(horizon_scale) == 0
        or any(isinstance(x, (bool, np.bool_)) for x in horizon_scale)
    ):
        raise ValueError("Expected a numeric horizon_scale vector")
    values = _arrays.numeric(
        horizon_scale, (len(horizon_scale),), "horizon_scale"
    )
    if (values <= 0).any() or any(int(h) > len(values) for h in leads):
        raise ValueError("Expected positive horizon_scale for every lead")
    return values[leads.astype(int) - 1]


def trajectory_intervals(
    errors: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    level: float = 0.9,
    window: int | None = None,
    horizon_scale: abc.Sequence[float] | None = None,
    disjoint: bool = False,
) -> pd.DataFrame:
    """Uses historical maximum errors to calibrate a band for all leads.

    Args:
        errors: Historical point forecasts with actual and available_at.
        targets: Point forecasts to annotate, possibly the same as errors.
            All issues in both frames must have the same set of leads.
        level: Nominal probability of covering all requested leads together.
        window: Optional limit on the most recently fully released issues.
        horizon_scale: Fixed positive scale for each lead starting at one.
            The maximum absolute error divided by scale is calibrated, then
            the radius at each lead is multiplied by its scale.
        disjoint: Restrict calibration to nonoverlapping target spans within
            each model and series. The target output retains every issue.

    Returns:
        A copy of targets with lower, upper and n_calibration. Counts are
        trajectories fully published strictly before each target origin in
        that series and model. Bounds are missing for unsupported ranks.

    Raises:
        ValueError: Invalid inputs, inconsistent paths or numeric overflow.
    """
    _history(errors)
    if targets is not errors:
        scoring.check_times(targets, history=False)
    leads = _grid(targets if not targets.empty else errors)
    scale = _scale(leads, horizon_scale)
    history = _paths(errors, leads, history=True)
    future = (
        history if targets is errors else _paths(targets, leads, history=False)
    )
    keep = history.retain(disjoint)
    actual = np.abs(_errors(errors))[history.positions]
    point = _values(targets, "prediction")
    try:
        with np.errstate(over="raise", invalid="raise", under="raise"):
            maximum = np.max(actual / scale, axis=1, initial=0.0)
            source = history.issues.assign(actual=maximum).loc[keep]
            band = scoring.intervals(
                source, future.issues, level=level, window=window
            )
            radii = np.empty(len(point))
            counts = np.empty(len(point), dtype=int)
            radii[future.positions] = band["upper"].to_numpy()[:, None] * scale
            counts[future.positions] = band["n_calibration"].to_numpy()[:, None]
            return targets.assign(
                lower=point - radii, upper=point + radii, n_calibration=counts
            )
    except FloatingPointError as error:
        raise ValueError("Trajectory band exceeds float64 range") from error


def _metrics(released, actual, lower, upper):
    """Compares joint and marginal coverage on identical complete issues."""
    usable = released & np.isfinite(lower).all(axis=1)
    hit = (actual >= lower) & (actual <= upper)
    selected = hit[usable]
    try:
        with np.errstate(over="raise"):
            width = upper[usable] - lower[usable]
    except FloatingPointError as error:
        raise ValueError("Trajectory width exceeds float64 range") from error
    return {
        "n": len(released),
        "n_released": int(released.sum()),
        "n_intervals": len(selected),
        "joint_coverage": (
            selected.all(axis=1).mean() if len(selected) else np.nan
        ),
        "marginal_coverage": selected.mean() if len(selected) else np.nan,
        "mean_width": _mean(width) if len(selected) else np.nan,
    }


def trajectory_scores(
    frame: pd.DataFrame,
    *,
    by: tuple[str, ...] = (),
    as_of: str | datetime.date | np.datetime64 | None = None,
    disjoint: bool = False,
) -> pd.DataFrame:
    """Measures simultaneous and marginal coverage on the same trajectories.

    Args:
        frame: Backtest with actual, available_at and paired lower and upper
            limits. Each issue must contain the same set of horizon labels.
        by: Additional groups drawn from unique_id and origin.
        as_of: Exclusive cutoff for both issuance and outcome publication.
        disjoint: Restrict evaluation to nonoverlapping target spans within
            each model and series, starting at the first issued forecast.

    Returns:
        One row per model and group with counts of issued, fully released
        and scored trajectories, joint coverage, marginal coverage and mean
        width. Only complete, fully released bands contribute to metrics.

    Raises:
        ValueError: Invalid paths, empty issued sample or numeric overflow.
    """
    if (
        not isinstance(by, tuple)
        or any(key not in _ID[1:] for key in by)
        or len(set(by)) != len(by)
    ):
        raise ValueError("Expected unique grouping columns")
    _history(frame, as_of)
    if not {"lower", "upper"}.issubset(frame):
        raise ValueError("Expected both lower and upper")
    paths = _paths(frame, _grid(frame), history=True)
    issues = paths.issues
    keep = paths.retain(disjoint)
    released = np.ones(len(issues), dtype=bool)
    if as_of is not None:
        cutoff = _cutoff(as_of)
        keep &= (issues["origin"] < cutoff).to_numpy()
        released = (issues["available_at"] < cutoff).to_numpy()
    if not keep.any():
        raise ValueError("Expected forecasts issued before the cutoff")
    lower, upper = scoring.bounds(frame)
    actual = _values(frame, "actual")
    keys = ("model", *by)
    rows = []
    retained = np.flatnonzero(keep)
    for loc in scoring.positions(issues.loc[keep], keys).values():
        indices = retained[loc]
        group = {key: issues[key].iloc[indices[0]] for key in keys}
        pos = paths.positions[indices]
        metrics = _metrics(
            released[indices], actual[pos], lower[pos], upper[pos]
        )
        rows.append({**group, **metrics})
    return pd.DataFrame(rows)
