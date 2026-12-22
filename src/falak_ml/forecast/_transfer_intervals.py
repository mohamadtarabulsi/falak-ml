# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/conformal_prediction.py (_compute_series_scales and
# _robust_scale_ratio, here _scale and _error_ratio).
# Modified for relative precision, tied errors and degenerate samples, with an
# error instead of a minimum scale for constant series.
"""Calibrate a fixed set of forecast recipes on a new panel."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_panel as panel
from falak_ml.forecast import _predictor_transfer as transfer
from falak_ml.forecast import _transfer_ranks
from falak_ml.forecast import density_ratio
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.scoring import _errors

_WEIGHTED = ("scale_aligned_weighted", "weighted_conformal")
_ALIGNED = ("scale_aligned_weighted", "scale_aligned")
_REPLAY = ("error_scaled", "recalibrate")


def _descriptors(history: pd.DataFrame) -> pd.DataFrame:
    """Extracts domain features before looking at any calibration errors."""
    groups = history.groupby("unique_id", observed=True)["y"]
    changes = groups.diff().abs().groupby(history["unique_id"], observed=True)
    table = groups.agg(["mean", "std", "count"]).assign(
        average_change=changes.mean(), median_change=changes.median()
    )
    if table.isna().any().any():
        raise ValueError("Density estimation needs two values per series")
    return table.reset_index()


def _scale(frame: pd.DataFrame, statistic: str) -> pd.Series:
    """Computes a released first-difference scale for each series."""
    change = frame.groupby("unique_id", observed=True)["y"].diff()
    groups = frame["unique_id"]
    if statistic == "std":
        result = change.groupby(groups, observed=True).std()
    elif statistic == "mad":
        center = change.groupby(groups, observed=True).transform("median")
        result = (change - center).abs().groupby(groups, observed=True).median()
    else:
        raise ValueError("Select mad or std for scale")
    if result.isna().any() or not np.isfinite(result).all():
        raise ValueError("Scaling needs enough finite first differences")
    # Resolve ties on discrete or trending series using typical absolute
    # movement. A fully constant series has no estimable relative scale.
    movement = change.abs().groupby(groups, observed=True).mean()
    scales = result.where(result > 0, movement)
    if (scales <= 0).any():
        raise ValueError("Constant series need a method without alignment")
    return scales


def _error_ratio(source: pd.DataFrame, target: pd.DataFrame) -> float:
    """Scales by error spread, with a nonzero fallback for tied samples."""
    src, tgt = _errors(source), _errors(target)
    src_abs = np.abs(src)
    tgt_abs = np.abs(tgt)
    iqr_src = float(np.percentile(src_abs, 75) - np.percentile(src_abs, 25))
    iqr_tgt = float(np.percentile(tgt_abs, 75) - np.percentile(tgt_abs, 25))
    # Use relative precision so the result is independent of the unit of y.
    tol_src = np.finfo(float).eps * src_abs.max()
    tol_tgt = np.finfo(float).eps * tgt_abs.max()
    if iqr_src > tol_src and iqr_tgt > tol_tgt:
        return iqr_tgt / iqr_src
    std_src = float(np.std(src)) if len(src) > 1 else 0.0
    std_tgt = float(np.std(tgt)) if len(tgt) > 1 else 0.0
    if std_src > tol_src and std_tgt > tol_tgt:
        return std_tgt / std_src
    if src_abs.any() and tgt_abs.any():
        return float(tgt_abs.mean() / src_abs.mean())
    if not src_abs.any() and not tgt_abs.any():
        return 1.0
    raise ValueError("Cannot scale a zero error sample. Use recalibrate.")


def _explicit_weights(
    weights: abc.Mapping | pd.Series,
    source: pd.DataFrame,
    target: pd.DataFrame,
) -> pd.Series:
    """Requires exact ID coverage, keeping the query weight in every rank."""
    if not isinstance(weights, (abc.Mapping, pd.Series)):
        raise ValueError("Use a series or mapping keyed by unique_id")
    series = pd.Series(weights)
    required = pd.concat([source["unique_id"], target["unique_id"]]).unique()
    if not series.index.is_unique or set(series.index) != set(required):
        raise ValueError("Supply one weight per source and target unique_id")
    if series.dtype.kind not in "iuf" or series.isna().any():
        raise ValueError("Use numeric weights")
    series = series.astype(float)
    if (
        not np.isfinite(series).all()
        or (series < 0).any()
        or (series.loc[target["unique_id"].unique()] <= 0).any()
    ):
        raise ValueError(
            "Need nonnegative finite weights and positive target weights"
        )
    return series


def _prefix(fit: fitting.Fit, evidence: pd.DataFrame) -> pd.DataFrame:
    """Excludes unreleased observations, including late historical rows."""
    start = evidence["origin"].min()
    history = fit.history
    released = history.loc[
        (history["ds"] < start) & (history["available_at"] < start)
    ]
    if set(released["unique_id"]) != set(evidence["unique_id"]):
        raise ValueError("Need history before calibration for every source ID")
    return released


def predict(
    config: fitting.Config,
    fit: fitting.Fit,
    history: DataSource,
    future: DataSource | None,
    *,
    model: str,
    method: str,
    windows: int | None,
    step: int | None,
    score: str,
    level: float,
    lower_tail: float,
    by: tuple[str, ...],
    scale: str,
    weights: abc.Mapping | pd.Series | None,
    estimator: str,
    cv: int,
    clip_quantile: float | None,
) -> pd.DataFrame:
    """Builds the evidence and forecasts before inverting the weighted CDF."""
    if method not in (*_REPLAY, *_ALIGNED, "weighted_conformal"):
        raise ValueError("Unknown transfer calibration method")
    if method not in _WEIGHTED and weights is not None:
        raise ValueError("Explicit weights require a weighted method")
    if method in _REPLAY:
        replay, state = panel.replay_target(
            config, fit, history, 10 if windows is None else windows, step
        )
        replay = replay.loc[replay["model"] == model]
    else:
        if windows is not None or step is not None:
            raise ValueError("Only target replay accepts windows and step")
        state = transfer.apply(fit, config.normalize(history), False)
    points = state.predict(None if future is None else read_data(future), model)
    if method == "recalibrate":
        evidence = replay
    else:
        if fit.calibration_history is not None:
            raise ValueError("Use the original predictor for source errors")
        table = calibration.evidence(fit)
        evidence = table.loc[table["model"] == model]
    if method in _REPLAY and replay["available_at"].max() >= state.first.origin:
        raise ValueError("Release target outcomes before calibration")
    calibration_scale = np.ones(len(evidence))
    target_scale = np.ones(len(points))
    importance = None
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            if method == "error_scaled":
                target_scale.fill(_error_ratio(evidence, replay))
            if method in _ALIGNED or method in _WEIGHTED:
                source = _prefix(fit, evidence)
                target = state.history.loc[
                    state.history["available_at"] < state.first.origin
                ]
                if method in _ALIGNED:
                    calibration_scale = (
                        evidence["unique_id"]
                        .map(_scale(source, scale))
                        .to_numpy(dtype=float)
                    )
                    target_scale = (
                        points["unique_id"]
                        .map(_scale(target, scale))
                        .to_numpy(dtype=float)
                    )
                if method in _WEIGHTED:
                    if weights is None:
                        ratios = density_ratio.estimate_density_ratio(
                            _descriptors(source),
                            _descriptors(target),
                            estimator=estimator,
                            cv=cv,
                            clip_quantile=clip_quantile,
                        )
                        weights = ratios.set_index("unique_id")["weight"]
                    importance = _explicit_weights(weights, evidence, points)
            return _transfer_ranks.intervals(
                evidence,
                points,
                calibration_scale=calibration_scale,
                target_scale=target_scale,
                weights=importance,
                by=by,
                score=score,
                level=level,
                lower_tail=lower_tail,
            )
        except FloatingPointError as error:
            raise ValueError(
                "Transfer interval exceeds float64 range"
            ) from error
