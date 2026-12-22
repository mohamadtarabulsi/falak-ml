# SPDX-License-Identifier: SUL-1.0
"""Calibrate and evaluate separate lower and upper forecast limits."""

import datetime
import fractions

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _cutoff
from falak_ml.forecast.scoring import _errors
from falak_ml.forecast.scoring import _radii
from falak_ml.forecast.scoring import _values

_KEYS = ("model", "unique_id", "horizon")
_Tails = tuple[fractions.Fraction, fractions.Fraction]


def _tails(level: float, lower_tail: float) -> _Tails:
    """Splits the miscoverage budget without rounding a conformal rank."""
    for name, value in (("level", level), ("lower_tail", lower_tail)):
        if not isinstance(value, (float, np.floating)) or not 0 < value < 1:
            raise ValueError(f"Expected {name} strictly between zero and one")
    total = 1 - fractions.Fraction(str(level))
    below = total * fractions.Fraction(str(lower_tail))
    if min(float(below), float(total - below)) <= 0:
        raise ValueError("Tail probabilities must be representable")
    return below, total - below


def _history(frame, as_of=None):
    """Checks that each outcome has a single publication and realized value."""
    scoring.check_times(frame, history=True)
    keys = ["unique_id", "ds"]
    if frame[[*keys, "available_at"]].drop_duplicates().duplicated(keys).any():
        raise ValueError("Conflicting release times for the same target")
    if as_of is not None:
        frame = frame.loc[frame["available_at"] < _cutoff(as_of)]
    if frame[[*keys, "actual"]].drop_duplicates().duplicated(keys).any():
        raise ValueError("Conflicting actuals for the same target")
    return frame


def _orders(errors, targets, tails, window):
    """Computes signed order statistics in each release-ordered window."""
    low = np.full(len(targets), np.nan)
    high = low.copy()
    counts = np.zeros(len(targets), dtype=int)
    if errors.empty or targets.empty:
        return low, high, counts
    source = errors.reset_index(drop=True).sort_values(
        ["available_at", "origin"]
    )
    signed = _errors(source)
    releases = source["available_at"].dt.as_unit("ns").array.asi8
    origins = targets["origin"].dt.as_unit("ns").array.asi8
    groups = scoring.positions(source, _KEYS)
    limit = None if window is None else min(window, len(source))
    for key, rows in scoring.positions(targets, _KEYS).items():
        if key not in groups:
            continue
        index = groups[key]
        # For the lower limit take the high quantile of prediction minus
        # actual. The upper limit uses the opposite signed residual.
        low[rows], counts[rows] = _radii(
            releases[index], signed[index], origins[rows], 1 - tails[0], limit
        )
        high[rows], _ = _radii(
            releases[index], -signed[index], origins[rows], 1 - tails[1], limit
        )
    low[np.isnan(high)] = np.nan
    high[np.isnan(low)] = np.nan
    return low, high, counts


def asymmetric_intervals(
    errors: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    level: float = 0.9,
    lower_tail: float = 0.5,
    window: int | None = None,
) -> pd.DataFrame:
    """Estimates two signed residual quantiles from earlier releases.

    Args:
        errors: Backtest rows with actual values and release timestamps.
        targets: Forecast rows to annotate. May be the same table as errors.
        level: Nominal probability inside both limits.
        lower_tail: Share of total miscoverage assigned to the lower tail.
        window: Optional maximum number of most recent releases per group.

    Returns:
        Targets with lower, upper and n_calibration per model, series and
        lead. Neither limit is set until both finite ranks are available.
        The interval need not contain a systematically biased forecast.

    Raises:
        ValueError: Invalid forecasts, settings or numeric overflow.
    """
    tails = _tails(level, lower_tail)
    if window is not None:
        window = _validation.positive(window, "window")
    _history(errors)
    if targets is not errors:
        scoring.check_times(targets, history=False)
    point = _values(targets, "prediction")
    low, high, counts = _orders(errors, targets, tails, window)
    try:
        with np.errstate(over="raise"):
            return targets.assign(
                lower=point - low, upper=point + high, n_calibration=counts
            )
    except FloatingPointError as error:
        raise ValueError("Forecast bounds exceed float64 range") from error


def _mean(values):
    """Averages nonnegative losses without overflowing the sum."""
    unit = np.max(values, initial=0.0)
    if unit == 0:
        return 0.0
    return unit * np.mean(values / unit)


def _metrics(actual, lower, upper, tails):
    """Scores paired bounds, including misses at their respective tail costs."""
    usable = np.isfinite(lower)
    truth, low, high = actual[usable], lower[usable], upper[usable]
    below, above = float(tails[0]), float(tails[1])
    try:
        with np.errstate(over="raise", invalid="raise"):
            width = high - low
            loss = (
                width
                + np.maximum(0, low - truth) / below
                + np.maximum(0, truth - high) / above
            )
    except FloatingPointError as error:
        raise ValueError("Interval score exceeds float64 range") from error
    n = len(truth)
    left = int(np.count_nonzero(truth < low))
    right = int(np.count_nonzero(truth > high))
    coverage = (n - left - right) / n if n else np.nan
    return {
        "n": len(actual),
        "n_intervals": n,
        "n_below": left,
        "n_above": right,
        "below_rate": left / n if n else np.nan,
        "above_rate": right / n if n else np.nan,
        "below_gap": left / n - below if n else np.nan,
        "above_gap": right / n - above if n else np.nan,
        "coverage": coverage,
        "coverage_gap": coverage - float(1 - sum(tails)),
        "mean_width": _mean(width) if n else np.nan,
        "interval_score": _mean(loss) if n else np.nan,
    }


def interval_diagnostics(
    frame: pd.DataFrame,
    *,
    level: float = 0.9,
    lower_tail: float = 0.5,
    by: tuple[str, ...] = (),
    as_of: str | datetime.date | np.datetime64 | None = None,
) -> pd.DataFrame:
    """Evaluates coverage and tail-specific costs on released outcomes.

    Args:
        frame: Historical forecasts with paired lower and upper limits.
        level: Nominal coverage used to construct the intervals.
        lower_tail: Fraction of miscoverage assigned to the lower tail.
        by: Additional groups drawn from unique_id, horizon and origin.
        as_of: Optional exclusive cutoff for observation releases.

    Returns:
        Counts, coverage, tail miss rates, observed minus nominal gaps,
        mean width and mean interval score. Missing pairs only count in n.

    Raises:
        ValueError: Invalid settings, forecasts, empty sample or overflow.
    """
    tails = _tails(level, lower_tail)
    if (
        not isinstance(by, tuple)
        or any(key not in ("unique_id", "origin", "horizon") for key in by)
        or len(set(by)) != len(by)
    ):
        raise ValueError("Expected unique grouping columns")
    observed = _history(frame, as_of)
    if observed.empty or not {"lower", "upper"}.issubset(observed):
        raise ValueError("Expected released observations with lower and upper")
    actual = _values(observed, "actual")
    lower, upper = scoring.bounds(observed)
    keys = ("model", *by)
    rows = []
    for loc in scoring.positions(observed, keys).values():
        group = {key: observed[key].iloc[loc[0]] for key in keys}
        metrics = _metrics(actual[loc], lower[loc], upper[loc], tails)
        rows.append({**group, **metrics})
    return pd.DataFrame(rows)
