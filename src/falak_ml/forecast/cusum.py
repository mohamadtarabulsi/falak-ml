# SPDX-License-Identifier: SUL-1.0
"""Monitors changes in forecast bias or released scores with tabular CUSUM."""

import dataclasses
import math

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast.anomalies import _Cutoff, _cutoff
from falak_ml.forecast.detection import Detector, _rows, _scores

_KEYS = ["unique_id", "horizon"]
_TIMES = ["origin", "ds", "available_at"]
_FORECAST = ["model", "actual", "prediction"]
_NUMERIC = [
    "baseline",
    "scale",
    "standardized",
    "cusum_up",
    "cusum_down",
    "anomaly_score",
]


def _read(
    data: pd.DataFrame,
    model: str | None,
    column: str | None,
    start: pd.Timestamp | None,
    stop: pd.Timestamp | None,
) -> pd.DataFrame:
    """Applies release checks before reading any outcome values."""
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique columns")
    fields = [*_KEYS, *_TIMES]
    required = {"unique_id", "ds", "available_at"}
    if model is not None:
        fields.extend(_FORECAST)
        required.update(fields)
    elif column is None or set(_FORECAST).intersection(data):
        raise ValueError("Specify a forecast model or standalone score column")
    if column is not None:
        required.add(column)
    if missing := required.difference(data):
        raise ValueError(f"Missing columns {sorted(missing)}")
    released = data["available_at"]
    if released.dtype.kind != "M" or released.dt.tz or released.isna().any():
        raise ValueError(
            "Expected timezone-naive UTC datetimes in available_at"
        )
    if model is not None:
        if model not in data["model"].values and len(data):
            raise ValueError("Expected a model from the backtest")
        data = data.loc[data["model"].eq(model)]
    if stop is not None:
        data = data.loc[data["available_at"] < stop]
    if data.empty:
        if model is None:
            data = data.assign(
                origin=data.get("origin", data["ds"]),
                horizon=data.get("horizon", 1),
            )
        return data[fields].reset_index(drop=True).assign(value=np.nan)

    rows = _rows(data, model, None)
    if start is not None:
        rows = rows.loc[rows["available_at"] >= start].reset_index(drop=True)
    rule = Detector(column=column, score="residual" if column is None else None)
    try:
        with np.errstate(over="raise"):
            values = _scores(rows, rule)
    except FloatingPointError as error:
        raise ValueError("Forecast residual exceeds float64 range") from error
    rows = rows[fields].assign(value=values)
    return rows.sort_values(["available_at", "ds", *_KEYS]).reset_index(
        drop=True
    )


@dataclasses.dataclass(frozen=True)
class _Side:
    """One cumulative sum with the first observation in its current run."""

    total: float = 0.0
    date: pd.Timestamp | None = None
    release: pd.Timestamp | None = None

    def add(
        self, increment: float, date: pd.Timestamp, release: pd.Timestamp
    ) -> "_Side":
        total = self.total + increment
        if not math.isfinite(total):
            raise ValueError("Cumulative sum exceeds float64 range")
        if total <= 0:
            return _Side()
        return _Side(total, self.date or date, self.release or release)


@dataclasses.dataclass(frozen=True)
class _Chart:
    """Frozen reference distribution and the two running chart values."""

    baseline: float
    scale: float
    count: int
    up: _Side = _Side()
    down: _Side = _Side()


def _reference(values: pd.Series, minimum: int, scale: float | None) -> _Chart:
    """Computes the baseline using only finite calibration observations."""
    observed = values.dropna().to_numpy()
    if len(observed) < minimum:
        raise ValueError("Every series and horizon needs min_history scores")
    if observed.min() == observed.max():
        if scale is None:
            raise ValueError("Constant scores need an explicit scale")
        return _Chart(float(observed[0]), scale, len(observed))
    try:
        with np.errstate(over="raise", invalid="raise"):
            center = float(observed.mean())
            if scale is None:
                scale = float(observed.std(ddof=1))
    except FloatingPointError as error:
        raise ValueError("Calibration exceeds float64 range") from error
    if scale <= 0:
        raise ValueError("Use an explicit scale for near-constant scores")
    return _Chart(center, scale, len(observed))


def _evidence(times: list[pd.Timestamp], dtype: np.dtype) -> pd.Series:
    """Keeps precision from an earlier batch even if the new one is coarser."""
    for stamp in times:
        if not pd.isna(stamp):
            dtype = np.promote_types(dtype, stamp.asm8.dtype)
    return pd.Series(times, dtype=dtype)


@dataclasses.dataclass(frozen=True)
class CusumMonitor:
    """Fitted cumulative sum charts with a fixed reference for each series.

    Create with fit_cusum. Each update returns a new monitor and decisions
    for the releases consumed. The input monitor can replay another scenario.
    """

    as_of: pd.Timestamp
    model: str | None
    column: str | None
    threshold: float
    allowance: float
    direction: str
    _charts: tuple[tuple[tuple[str | int, int], _Chart], ...] = (
        dataclasses.field(repr=False)
    )

    def summary(self) -> pd.DataFrame:
        """Returns fitted reference statistics and current post-reset sums."""
        return pd.DataFrame(
            [
                {
                    "unique_id": key[0],
                    "horizon": key[1],
                    "n_history": chart.count,
                    "baseline": chart.baseline,
                    "scale": chart.scale,
                    "cusum_up": chart.up.total,
                    "cusum_down": chart.down.total,
                }
                for key, chart in self._charts
            ]
        )

    def score(
        self, data: pd.DataFrame, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Replays releases from the current cutoff to an optional open end."""
        stop = None if as_of is None else _cutoff(as_of)
        return self._replay(data, stop)[1]

    def update(
        self, data: pd.DataFrame, *, as_of: _Cutoff
    ) -> tuple["CusumMonitor", pd.DataFrame]:
        """Advances to a later cutoff and returns decisions in release order.

        Args:
            data: Full history or all reports in [old cutoff, new cutoff).
                Each target has one immutable publication per forecast lead.
            as_of: Exclusive release cutoff, expressed in timezone-naive UTC.

        Returns:
            Updated monitor and one row per new release. is_anomaly marks a
            threshold crossing. change_start and change_available_at locate
            the first evidence in the run that triggered that decision.

        Raises:
            ValueError: Invalid inputs, unknown series or leads, or overflow.
        """
        stop = _cutoff(as_of)
        charts, decisions = self._replay(data, stop)
        return dataclasses.replace(self, as_of=stop, _charts=charts), decisions

    def _replay(
        self, data: pd.DataFrame, stop: pd.Timestamp | None
    ) -> tuple[tuple, pd.DataFrame]:
        if stop is not None and stop <= self.as_of:
            raise ValueError("as_of must be later than the current cutoff")
        rows = _read(data, self.model, self.column, self.as_of, stop)
        charts = dict(self._charts)
        numbers = np.full((len(rows), len(_NUMERIC)), np.nan)
        counts = np.empty(len(rows), dtype=int)
        flags = pd.array([pd.NA] * len(rows), dtype="boolean")
        directions = ["inconclusive"] * len(rows)
        dates = [pd.NaT] * len(rows)
        releases = [pd.NaT] * len(rows)
        for i, row in enumerate(rows.itertuples(index=False)):
            key = row.unique_id, row.horizon
            if key not in charts:
                raise ValueError(f"No fitted reference for {key}")
            chart = charts[key]
            counts[i] = chart.count
            numbers[i, :2] = chart.baseline, chart.scale
            if math.isnan(row.value):
                continue
            z = (row.value - chart.baseline) / chart.scale
            if not math.isfinite(z):
                raise ValueError("Standardized value exceeds float64 range")
            up, down = chart.up, chart.down
            if self.direction != "down":
                up = up.add(z - self.allowance, row.ds, row.available_at)
            if self.direction != "up":
                down = down.add(-z - self.allowance, row.ds, row.available_at)
            side = up if up.total > down.total else down
            numbers[i, 2:] = z, up.total, down.total, side.total
            flags[i] = side.total >= self.threshold
            if flags[i]:
                directions[i] = "up" if side is up else "down"
                dates[i], releases[i] = side.date, side.release
                up, down = _Side(), _Side()
            else:
                directions[i] = "inside"
            charts[key] = dataclasses.replace(chart, up=up, down=down)
        rows[_NUMERIC] = numbers
        return tuple(charts.items()), rows.assign(
            n_history=counts,
            threshold=self.threshold,
            is_anomaly=flags,
            direction=pd.Series(directions, dtype="str"),
            change_start=_evidence(dates, dtype=rows["ds"].dtype),
            change_available_at=_evidence(
                releases, dtype=rows["available_at"].dtype
            ),
        )


def fit_cusum(
    data: pd.DataFrame,
    *,
    as_of: _Cutoff,
    model: str | None = None,
    column: str | None = None,
    min_history: int = 20,
    threshold: float = 5.0,
    allowance: float = 0.5,
    direction: str = "both",
    scale: float | None = None,
) -> CusumMonitor:
    """Fits CUSUM charts on observations released strictly before as_of.

    Args:
        data: Forecast backtest, or a score table with unique_id, ds and
            available_at. Times must be timezone-naive UTC.
        as_of: First instant eligible for monitoring.
        model: Required model name for backtests.
        column: Numeric signal. Defaults to actual minus prediction for
            forecasts. Missing custom scores do not advance the chart.
        min_history: Minimum observed calibration count per series and lead.
        threshold: Alert when a cumulative sum reaches this positive limit.
        allowance: Nonnegative amount subtracted from each standardized
            increment. A common choice is half the shift of interest.
        direction: Monitor "up", "down" or "both".
        scale: Positive common scale in signal units. The default estimates
            the sample standard deviation separately for each chart.

    Returns:
        A monitor with zero initial sums and fixed reference statistics.

    Raises:
        ValueError: Invalid arguments, too few releases or unusable scale.
    """
    stop = _cutoff(as_of)
    minimum = _validation.positive(min_history, "min_history")
    if minimum < 2:
        raise ValueError("min_history must be at least two")
    for name, value in (("model", model), ("column", column)):
        if value is not None and (
            not isinstance(value, str) or not value.strip()
        ):
            raise ValueError(f"Expected a nonempty {name}")
    if not isinstance(direction, str) or direction not in (
        "up",
        "down",
        "both",
    ):
        raise ValueError("Expected direction up, down or both")
    threshold = float(_arrays.numeric(threshold, (), "threshold"))
    allowance = float(_arrays.numeric(allowance, (), "allowance"))
    if threshold <= 0 or allowance < 0:
        raise ValueError("Use a positive threshold and nonnegative allowance")
    if scale is not None:
        scale = float(_arrays.numeric(scale, (), "scale"))
        if scale <= 0:
            raise ValueError("Expected positive scale")
    rows = _read(data, model, column, None, stop)
    if rows.empty:
        raise ValueError("No calibration data released before as_of")
    charts = tuple(
        (key, _reference(group["value"], minimum, scale))
        for key, group in rows.groupby(_KEYS, observed=True)
    )
    return CusumMonitor(
        stop, model, column, threshold, allowance, direction, charts
    )
