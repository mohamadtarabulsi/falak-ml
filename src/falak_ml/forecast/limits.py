# SPDX-License-Identifier: SUL-1.0
"""Fits asymmetric component limits without using later observations."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast._incidents import _values
from falak_ml.forecast._validation import positive
from falak_ml.forecast.alerts import aggregate_alerts
from falak_ml.forecast.anomalies import _Cutoff, _cutoff
from falak_ml.forecast.anomaly import _residuals
from falak_ml.forecast.detection import _rows
from falak_ml.forecast.scoring import _check

_Bound = float | abc.Mapping[str | int, float | None] | None
_KEYS = ["unique_id", "ds", "origin", "horizon"]


@dataclasses.dataclass(frozen=True)
class _Signal:
    """Identifies a score stream or a single model and lead."""

    column: str | None
    model: str | None
    horizon: int

    def read(
        self, data: pd.DataFrame, cutoff: pd.Timestamp | None
    ) -> pd.DataFrame:
        """Reads scores only after filtering model, release and horizon."""
        rows = _rows(data, self.model, cutoff)
        rows = rows.loc[rows["horizon"] == self.horizon].reset_index(drop=True)
        if self.column is None:
            values = _residuals(rows)
        elif self.column in rows:
            values = _values(rows[self.column])
        else:
            raise ValueError(f"Missing signal column {self.column}")
        return rows[[*_KEYS, "available_at"]].assign(value=values)

    def calendar(
        self, data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp | None
    ) -> pd.DataFrame:
        """Retains scheduled observations even before their publication."""
        rows = data
        if self.model is not None:
            rows = rows.loc[rows["model"] == self.model]
        if "horizon" in rows:
            rows = rows.loc[rows["horizon"] == self.horizon]
        elif self.horizon != 1:
            raise ValueError("Missing horizon for a multi-step signal")
        if end is not None:
            rows = rows.loc[rows["ds"] < end]
        dates = rows[["unique_id", "ds"]].assign(
            origin=rows.get("origin", rows["ds"]), horizon=self.horizon
        )
        dates = dates[dates["origin"] >= start]
        if dates.duplicated(["unique_id", "ds"]).any():
            raise ValueError("Duplicate targets at the same horizon")
        return dates.sort_values(["unique_id", "ds"], ignore_index=True)


def _parameters(
    bound: _Bound, series: tuple, method: str
) -> dict[str | int, float | None]:
    """Resolves and validates parameters against the released ID set."""
    if isinstance(bound, abc.Mapping):
        _check(pd.DataFrame({"unique_id": list(bound)}), ("unique_id",))
        if set(bound) != set(series):
            raise ValueError("Each bound mapping must cover all fitted series")
    result = {}
    for uid in series:
        value = bound[uid] if isinstance(bound, abc.Mapping) else bound
        if value is not None:
            value = _arrays.numeric(value, (), "bound").item()
            if method == "quantile" and not 0 <= value <= 1:
                raise ValueError("Expected quantiles in [0, 1]")
            if method == "iqr" and value < 0:
                raise ValueError("Expected nonnegative IQR multipliers")
        result[uid] = value
    return result


def _bounds(
    history: np.ndarray, method: str, low: float | None, high: float | None
) -> tuple[float | None, float | None]:
    """Estimates each enabled side in the units of the input signal."""
    if low is None and high is None:
        raise ValueError("Enable at least one bound for each series")
    if method != "iqr" and low is not None and high is not None and low > high:
        raise ValueError("Lower bound exceeds upper bound")
    try:
        with np.errstate(over="raise", invalid="raise"):
            if method == "quantile":
                if low is not None:
                    low = float(np.quantile(history, low))
                if high is not None:
                    high = float(np.quantile(history, high))
            if method == "iqr":
                first, third = np.quantile(history, [0.25, 0.75])
                spread = third - first
                if low is not None:
                    low = float(first - low * spread)
                if high is not None:
                    high = float(third + high * spread)
    except FloatingPointError as error:
        raise ValueError("Limit exceeds float64 range") from error
    return low, high


@dataclasses.dataclass(frozen=True)
class _Limit:
    """Stores immutable fitted bounds and the number of observations."""

    unique_id: str | int
    lower: float | None
    upper: float | None
    n_history: int


@dataclasses.dataclass(frozen=True)
class SignalLimits:
    """Frozen limits for individual series at a common cutoff and lead."""

    as_of: pd.Timestamp
    method: str
    _signal: _Signal
    _limits: tuple[_Limit, ...]

    @property
    def limits(self) -> pd.DataFrame:
        """Returns fitted bounds and counts, with NaN on disabled sides."""
        return pd.DataFrame(
            [dataclasses.asdict(item) for item in self._limits]
        ).astype({"lower": float, "upper": float})

    @property
    def series(self) -> tuple[str | int, ...]:
        """Returns the voters discovered from released training observations."""
        return tuple(item.unique_id for item in self._limits)

    def detect(
        self, data: pd.DataFrame, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Checks later signals against fixed limits without updating them.

        Args:
            data: Same schema as at fit. Training rows are optional.
            as_of: Exclusive UTC cutoff for dates and releases.

        Returns:
            One row per scheduled series and date with origin at or after
            fitting. Missing or unreleased scores have no decision.

        Raises:
            ValueError: Invalid inputs, unseen series or incompatible cutoff.
        """
        end = None if as_of is None else _cutoff(as_of)
        if end is not None and end <= self.as_of:
            raise ValueError("Score as_of must be later than fit as_of")
        rows = self._signal.read(data, end)
        dates = self._signal.calendar(data, self.as_of, end)
        if not dates["unique_id"].isin(self.series).all():
            raise ValueError("Unexpected series outside the fitted set")
        result = dates.merge(rows, on=_KEYS, how="left", validate="one_to_one")
        result = result.merge(
            self.limits, on="unique_id", how="left", validate="many_to_one"
        )
        value = result["value"]
        below = value < result["lower"]
        above = value > result["upper"]
        direction = np.select(
            [below, above, value.notna()],
            ["below", "above", "inside"],
            default="inconclusive",
        )
        flags = (below | above).astype("boolean").where(value.notna())
        return result.assign(direction=direction, is_anomaly=flags)

    def events(
        self,
        data: pd.DataFrame,
        *,
        vote: str | int = "majority",
        as_of: _Cutoff | None = None,
    ) -> pd.DataFrame:
        """Combines alerts across the fitted series using aggregate_alerts."""
        return aggregate_alerts(
            self.detect(data, as_of=as_of), series=self.series, vote=vote
        )


def fit_signal_limits(
    data: pd.DataFrame,
    *,
    as_of: _Cutoff,
    model: str | None = None,
    column: str | None = None,
    horizon: int = 1,
    method: str = "quantile",
    lower: _Bound = None,
    upper: _Bound = None,
    min_history: int = 20,
) -> SignalLimits:
    """Freezes separate lower and upper limits for each released series.

    Args:
        data: Backtest or scores with unique_id, ds and available_at.
            Standalone scores default to origin ds and horizon one.
        as_of: Exclusive training release cutoff in naive UTC.
        model: Backtest model. Defaults to signed actual minus prediction
            when a model is supplied without a signal column.
        column: Numeric signal. Required for standalone input.
        horizon: Single lead to calibrate and monitor.
        method: "quantile", "iqr" or "fixed".
        lower: Lower quantile, lower IQR multiplier or fixed minimum.
            Supply one value or a mapping from each ID to a value or None.
        upper: Upper parameter in the same format. None disables a side.
            Omitting both selects 1st and 99th percentiles or 1.5 times
            IQR below and above the quartiles, depending on method.
        min_history: Minimum released, nonmissing scores per series for
            learned limits. Fixed limits only need a released row per ID.

    Returns:
        Immutable decision limits. Equality to a limit is in range.

    Raises:
        ValueError: Invalid data, parameters or insufficient training scores.
    """
    cutoff = _cutoff(as_of)
    lead = positive(horizon, "horizon")
    minimum = positive(min_history, "min_history")
    if not isinstance(method, str) or method not in (
        "quantile",
        "iqr",
        "fixed",
    ):
        raise ValueError("Expected quantile, iqr or fixed method")
    if column is None and model is None:
        raise ValueError("Specify column for standalone scores")
    if column is not None and (
        not isinstance(column, str) or not column.strip()
    ):
        raise ValueError("Expected a nonempty signal column name")
    if lower is None and upper is None and method != "fixed":
        lower, upper = (0.01, 0.99) if method == "quantile" else (1.5, 1.5)

    signal = _Signal(column, model, lead)
    rows = signal.read(data, cutoff)
    if rows.empty:
        raise ValueError("No released training rows for this horizon")
    series = tuple(sorted(rows["unique_id"].unique()))
    lows = _parameters(lower, series, method)
    highs = _parameters(upper, series, method)
    fitted = []
    for uid, group in rows.groupby("unique_id", observed=True, sort=True):
        history = group["value"].dropna().to_numpy()
        if method != "fixed" and len(history) < minimum:
            raise ValueError(f"Too few released scores for {uid!r}")
        lo, hi = _bounds(history, method, lows[uid], highs[uid])
        fitted.append(_Limit(uid, lo, hi, len(history)))
    return SignalLimits(cutoff, method, signal, tuple(fitted))
