# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/utils/statistics.py (plot_residuals_analysis)
# Changes: overlay a fitted normal on a selected historical error stream,
# validate calendar and release times and report serial dependence by lead.
"""Check held-out residuals for serial dependence and non-normality."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal, stats

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation
from falak_ml.forecast.anomalies import _Cutoff
from falak_ml.forecast.diagnostic_plots import plot_residuals
from falak_ml.forecast.historical_errors import residuals
from falak_ml.forecast.panel import _calendar
from falak_ml.forecast.regression_cv import RegressionBacktest
from falak_ml.forecast.runner import Run

_KEYS = ["model", "unique_id", "horizon"]
_LAGS = ["lag", "acf", "ljung_box", "ljung_box_p"]


def _scheduled(dates: pd.DatetimeIndex, freq: str) -> int:
    """Counts slots spanned by released observations without expanding ticks."""
    if not dates.is_unique:
        raise ValueError("Duplicate target dates within a fixed forecast lead")
    start = dates[0]
    _calendar(start, 1, freq)
    offset = _frequencies.rule(freq)
    if isinstance(offset, _frequencies.FIXED):
        distance = int(offset.nanos)
        if any((date.value - start.value) % distance for date in dates):
            raise ValueError("Target dates do not align with freq")
        return 1 + (dates[-1].value - start.value) // distance
    expected = pd.date_range(start, dates[-1], freq=offset)
    if not dates.isin(expected).all():
        raise ValueError("Target dates do not align with freq")
    return len(expected)


def _standardize(values: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Scales finite errors before centering and squaring."""
    scale = float(np.max(np.abs(values))) or 1.0
    unit = values / scale
    mean = float(unit.mean())
    # Remove a large common level before computing the centered vector.
    delta = unit - unit[0]
    delta -= delta.mean()
    std = float(np.sqrt(np.mean(np.square(delta))))
    return (
        mean * scale,
        min(std, 1.0) * scale,
        delta / std if std else delta,
    )


def _dependence(errors: np.ndarray, limit: int) -> pd.DataFrame:
    """Calculates biased ACF and cumulative Ljung-Box statistics."""
    size = len(errors)
    lags = np.arange(1, min(size // 5, limit) + 1)
    energy = errors @ errors
    # Direct products avoid allocating a full convolution for a few lags.
    if len(lags) <= 64:
        acf = np.array([errors[:-k] @ errors[k:] for k in lags]) / energy
    else:
        products = signal.correlate(errors, errors, method="fft")
        acf = products[size - 1 + lags] / energy
    statistic = size * (size + 2) * np.cumsum(acf**2 / (size - lags))
    return pd.DataFrame(
        {
            "lag": lags,
            "acf": acf,
            "ljung_box": statistic,
            "ljung_box_p": (
                stats.chi2.sf(statistic, lags) if size >= 20 else np.nan
            ),
        }
    )


def _report(
    part: pd.DataFrame, freq: str, limit: int
) -> tuple[dict, pd.DataFrame]:
    """Summarizes one stream with a fixed model, series and lead."""
    dates = pd.DatetimeIndex(part.ds)
    scheduled = _scheduled(dates, freq)
    mean, std, errors = _standardize(part.residual.to_numpy())
    count = len(part)
    status = "ok"
    if count < scheduled:
        status = "gaps"
    elif count < 5:
        status = "short"
    elif not np.any(errors):
        status = "constant"
    lags = pd.DataFrame(columns=_LAGS)
    normality_p = np.nan
    if status == "ok":
        lags = _dependence(errors, limit)
        if count >= 20:
            normality_p = float(stats.normaltest(errors).pvalue)
    return {
        "first": dates[0],
        "last": dates[-1],
        "n": count,
        "freq": freq,
        "scheduled": scheduled,
        "observed_fraction": count / scheduled,
        "mean_residual": mean,
        "std": std,
        "status": status,
        "normality_p": normality_p,
        "max_lag": len(lags),
        "ljung_box_p": (lags.ljung_box_p.iloc[-1] if len(lags) else np.nan),
    }, lags


def _overlay(axis: Any, residual: pd.Series, num_bins: int) -> None:
    """Draws the fitted normal density on a histogram's count scale."""
    res_values = residual.to_numpy()
    res_mean, res_std, _ = _standardize(res_values)
    res_min, res_max = (
        min(res_values),
        max(res_values),
    )
    x = np.linspace(res_min, res_max, 100)
    axis.plot(
        x,
        stats.norm(res_mean, res_std).pdf(x)
        * len(residual)
        * (res_max - res_min)
        / num_bins,
        color="#AB4D26",
        label="Fitted normal",
    )
    axis.legend()


@dataclasses.dataclass(frozen=True)
class ResidualDiagnostics:
    """Checks one independent stream of errors at a time.

    Attributes:
        rows: Released historical forecast rows and signed errors.
        summary: Coverage, error moments, status and test results per stream.
        lags: One row per stream and tested lag, in forecast issue periods.
    """

    rows: pd.DataFrame
    summary: pd.DataFrame
    lags: pd.DataFrame

    def plot(
        self,
        *,
        model: str | None = None,
        unique_id: str | int | None = None,
        horizon: int | None = None,
        bins: int = 20,
    ) -> Any:
        """Plots one complete, varying stream with the diagnostics extra."""
        if horizon is not None:
            horizon = _validation.positive(horizon, "horizon")
        if isinstance(unique_id, (bool, np.bool_)):
            raise ValueError("Expected a string or integer unique_id")
        records = self.summary
        for key, value in zip(_KEYS, (model, unique_id, horizon)):
            if value is not None:
                records = records.loc[records[key] == value]
        if len(records) != 1:
            raise ValueError("Select one model, unique_id and horizon")
        record = records.iloc[0]
        if record.status != "ok":
            raise ValueError(
                f"Cannot plot residuals with status {record.status}"
            )
        data = (
            self.rows.loc[(self.rows[_KEYS] == record[_KEYS]).all(axis=1)]
            .set_index("ds")
            .residual
        )
        data.index = pd.DatetimeIndex(data.index, freq=record.freq)
        # The plot backend computes sample moments on the original scale.
        safe = np.sqrt(np.finfo(float).max / len(data)) / 2
        if data.abs().max() > safe or record["std"] < np.sqrt(
            np.finfo(float).tiny
        ):
            raise ValueError("Rescale residuals before plotting")
        figure = plot_residuals(data, max_lag=int(record.max_lag), bins=bins)
        _overlay(figure.axes[1], data, bins)
        return figure


def residual_diagnostics(
    backtest: Run | RegressionBacktest | pd.DataFrame,
    *,
    freq: str = "D",
    max_lag: int = 10,
    as_of: _Cutoff | None = None,
) -> ResidualDiagnostics:
    """Tests for serial correlation within fixed-lead historical errors.

    Args:
        backtest: Inputs accepted by residuals(), including sampled and
            quantile predictions. Distributions use the median.
        freq: Expected spacing of target dates at the same lead.
        max_lag: Upper bound on tested lags, capped at one fifth of n.
        as_of: Restrict to outcomes released strictly before this UTC time.

    Returns:
        Per-model, series and lead diagnostics for released observations.
        Gaps, constants and short streams have no lag statistics. Asymptotic
        p-values require at least twenty observations.

    Raises:
        ValueError: Invalid historical forecasts, cadence or lag setting.
    """
    limit = _validation.positive(max_lag, "max_lag")
    rows = residuals(backtest, as_of=as_of).rows.sort_values(
        [*_KEYS, "ds"], ignore_index=True
    )
    summaries, tables = [], []
    for key, part in rows.groupby(_KEYS, observed=True, sort=False):
        identity = dict(zip(_KEYS, key))
        summary, lags = _report(part, freq, limit)
        summaries.append({**identity, **summary})
        if not lags.empty:
            tables.append(lags.assign(**identity))
    columns = [*_KEYS, *_LAGS]
    table = (
        pd.concat(tables, ignore_index=True)[columns]
        if tables
        else pd.DataFrame(columns=columns)
    )
    return ResidualDiagnostics(rows, pd.DataFrame(summaries), table)
