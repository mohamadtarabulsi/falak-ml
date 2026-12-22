# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4, models/autogluon_tabular/mlforecast.py
# (AbstractMLForecastModel._save_residuals_std and _add_gaussian_quantiles).
# Changes: release-aware prefixes by model, explicit leads and bridge periods,
# validated cold-start history and long-form forecasts with calibration records.
"""Gaussian forecast quantiles from out-of-sample point errors."""

from collections import abc

import numpy as np
import pandas as pd
from scipy import special

from falak_ml.forecast import _distributions
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import scoring
from falak_ml.forecast.asymmetric import _history
from falak_ml.forecast.ranking import check_training_time
from falak_ml.forecast.scoring import _errors
from falak_ml.forecast.scoring import _values

_KEYS = ("model", "unique_id")


def _forecast_rows(frame: pd.DataFrame, *, historical: bool) -> None:
    """Reject ambiguous grids and in-sample time stamps."""
    if historical:
        _history(frame)
    else:
        scoring.check_times(frame, history=False)
    if frame.empty or {"quantile", "sample"}.intersection(frame.columns):
        raise ValueError("Expected nonempty point forecasts")
    check_training_time(frame)
    if "bridge" in frame:
        bridge = frame["bridge"]
        if (
            bridge.dtype.kind not in "iu"
            or bridge.isna().any()
            or (bridge < 0).any()
        ):
            raise ValueError("Expected nonnegative integer bridge periods")


def _calibrate(history: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Compute each model and item's cumulative validation RMSE by release."""
    source = history.reset_index(drop=True).sort_values(
        ["available_at", "origin", "horizon"]
    )
    residuals = np.abs(_errors(source))
    releases = source["available_at"].dt.as_unit("ns").array.asi8
    origins = targets["origin"].dt.as_unit("ns").array.asi8
    scales = np.full(len(targets), np.nan)
    count = np.zeros(len(targets), dtype=int)
    last = np.full(
        len(targets), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"
    )
    groups = scoring.positions(source, _KEYS)
    for key, rows in scoring.positions(targets, _KEYS).items():
        if key not in groups:
            continue
        index = groups[key]
        n = np.searchsorted(releases[index], origins[rows], side="left")
        rows = rows[n > 0]
        n = n[n > 0]
        if rows.size == 0:
            continue
        # A running Euclidean norm avoids squaring very large residuals.
        norms = np.hypot.accumulate(residuals[index[: n.max()]])
        scales[rows] = norms[n - 1] / np.sqrt(n)
        count[rows] = n
        last[rows] = releases[index[n - 1]].astype("datetime64[ns]")
    return targets.reset_index(drop=True).assign(
        n_calibration=count,
        calibration_end=last,
        residual_scale=scales,
        scale_source="validation",
    )


def _cold_start(frame: pd.DataFrame, past: pd.DataFrame, freq: str) -> None:
    """Fill missing validation scales with in-sample first-difference RMSE."""
    values = panel.prepare(past, freq=freq, allow_unequal_starts=True).frame
    if (values["available_at"] >= frame["origin"].min()).any():
        raise ValueError("All past labels must be released before first origin")
    groups = scoring.positions(values, ("unique_id",))
    missing = frame["n_calibration"].to_numpy() == 0
    for key, positions in scoring.positions(frame, ("unique_id",)).items():
        mask = positions[missing[positions]]
        if mask.size == 0 or str(key) not in groups:
            continue
        group = values.iloc[groups[str(key)]]
        diffs = np.diff(group["y"].to_numpy(dtype=float))
        scale = (
            np.hypot.reduce(diffs) / np.sqrt(len(diffs)) if len(diffs) else 1.0
        )
        frame.loc[mask, "calibration_end"] = group["available_at"].max()
        frame.loc[mask, "residual_scale"] = scale
        frame.loc[mask, "scale_source"] = (
            "differences" if len(diffs) else "unit"
        )


def _quantiles(frame: pd.DataFrame, levels: np.ndarray) -> pd.DataFrame:
    """Widen uncertainty with the actual number of unobserved periods."""
    lead = _values(frame, "horizon")
    if "bridge" in frame:
        lead = lead + _values(frame, "bridge")
    normal_scale_per_timestep = np.sqrt(lead)
    residuals_std_per_timestep = frame["residual_scale"].to_numpy()
    std_per_timestep = residuals_std_per_timestep * normal_scale_per_timestep
    center = _values(frame, "prediction")
    predictions = center[:, None] + np.outer(
        std_per_timestep, special.ndtri(levels)
    )
    if not np.isfinite(predictions).all():
        raise ValueError("Gaussian quantile exceeds float64 range")
    result = frame.drop(columns=["lower", "upper"], errors="ignore").assign(
        raw_prediction=center, scale=std_per_timestep
    )
    return _distributions.expand(result, "quantile", levels).assign(
        prediction=predictions.ravel()
    )


def gaussian_quantiles(
    history: pd.DataFrame,
    targets: pd.DataFrame | None = None,
    *,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
    min_count: int = 1,
    past: pd.DataFrame | None = None,
    freq: str = "D",
) -> pd.DataFrame:
    """Add validation-based Gaussian quantiles to point forecasts.

    Args:
        history: Out-of-sample point forecasts with actuals and available_at.
            Each model and series pools all supplied validation horizons.
        targets: Point forecasts to convert. Omit to replay history and
            skip warmup rows with fewer than min_count released errors.
        quantiles: Distinct probabilities strictly between zero and one.
        min_count: Minimum number of released residuals per model and series.
        past: Optional regular target history for explicit targets without
            any released validation errors. Uses first-difference RMSE, or a
            unit scale with a single observation. Every label must have been
            released strictly before the earliest forecast origin.
        freq: Pandas calendar frequency for past.

    Returns:
        Long quantile rows with raw_prediction, n_calibration, calibration_end,
        scale_source, residual_scale and a scale adjusted for the horizon and
        bridge periods. Only validation errors released before each forecast
        origin enter its scale estimate.

    Raises:
        ValueError: For invalid inputs, insufficient calibration data or
            unrepresentable forecasts.
    """
    minimum = _validation.positive(min_count, "min_count")
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantiles")
    _forecast_rows(history, historical=True)
    if targets is None:
        if past is not None:
            raise ValueError("past requires explicit targets")
    else:
        _forecast_rows(targets, historical=False)
        if not targets["model"].isin(history["model"]).all():
            raise ValueError("Unknown model in targets")
    with np.errstate(over="ignore", invalid="ignore"):
        frame = _calibrate(history, history if targets is None else targets)
        if past is not None:
            _cold_start(frame, past, freq)
        valid = frame["n_calibration"].ge(minimum) | frame["scale_source"].ne(
            "validation"
        )
        if not valid.any() or (targets is not None and not valid.all()):
            raise ValueError("Insufficient released calibration errors")
        return _quantiles(frame.loc[valid], levels)
