# SPDX-License-Identifier: SUL-1.0
"""Combines anomaly detectors calibrated on earlier releases."""

from collections import abc
import dataclasses
import numbers

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast.anomalies import _Cutoff, _released, _score
from falak_ml.forecast.detection_metrics import detection_scores

__all__ = ["Detector", "detect", "detection_scores"]

_DEFAULTS = {
    "fixed": None,
    "quantile": 0.95,
    "iqr": 1.5,
    "mad": 3.0,
    "isolation_forest": 0.05,
}
_TARGET = ["unique_id", "ds"]


def _parameter(method: str, cutoff: float | None) -> float:
    """Validates the method-specific cutoff before any fitting."""
    if not isinstance(method, str) or method not in _DEFAULTS:
        raise ValueError(f"Expected a method in {list(_DEFAULTS)}")
    value = _DEFAULTS[method] if cutoff is None else cutoff
    if not isinstance(value, numbers.Real) or isinstance(
        value, (bool, np.timedelta64)
    ):
        raise ValueError("Expected a finite numeric cutoff")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("Cutoff exceeds float64 range") from error
    if not np.isfinite(result):
        raise ValueError("Expected a finite numeric cutoff")
    if isinstance(value, numbers.Integral) and int(value) != int(result):
        raise ValueError("Integer precision loss in cutoff")
    if method == "quantile" and not 0 < result < 1:
        raise ValueError("Expected a quantile in (0, 1)")
    if method == "isolation_forest" and not 0 < result <= 0.5:
        raise ValueError("Expected a contamination rate in (0, 0.5]")
    if method in {"mad", "iqr"} and result < 0:
        raise ValueError("Expected a nonnegative cutoff multiplier")
    return result


@dataclasses.dataclass(frozen=True)
class Detector:
    """Specifies a score and the rule for flagging unusual observations.

    Attributes:
        method: One of fixed, quantile, iqr, mad or isolation_forest.
        cutoff: Absolute threshold for fixed, quantile level, upper fence
            multiplier for iqr or mad, or forest contamination rate.
        score: Absolute error ("absolute", the default), actual minus
            prediction ("residual") or the reverse ("shortfall").
        column: Alternative numeric score column available with the outcome.
        min_history: Minimum earlier observations for a fitted rule.
        window: Use at most this many earlier scores in release order.
    """

    method: str = "quantile"
    cutoff: float | None = None
    _: dataclasses.KW_ONLY
    score: str | None = None
    column: str | None = None
    min_history: int = 20
    window: int | None = None

    def __post_init__(self) -> None:
        _parameter(self.method, self.cutoff)
        if self.column is not None and (
            not isinstance(self.column, str)
            or not self.column.strip()
            or self.score is not None
        ):
            raise ValueError("Provide one score or a nonempty column name")
        if self.score is not None and (
            not isinstance(self.score, str)
            or self.score not in ("absolute", "residual", "shortfall")
        ):
            raise ValueError("Expected absolute, residual or shortfall score")
        minimum = _validation.positive(self.min_history, "min_history")
        if self.method == "isolation_forest" and minimum < 2:
            raise ValueError("Isolation forests need min_history >= 2")
        if self.window is not None:
            if self.method == "fixed":
                raise ValueError("Fixed thresholds do not use a window")
            if _validation.positive(self.window, "window") < minimum:
                raise ValueError("window must be at least min_history")


def _rows(
    data: pd.DataFrame, model: str | None, as_of: _Cutoff | None
) -> pd.DataFrame:
    """Applies the backtest release policy to forecasts and score streams."""
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique columns")
    if model is not None:
        rows = _released(data, model, as_of)
    else:
        if {"model", "actual", "prediction"}.intersection(data):
            raise ValueError("Specify model for forecast data")
        if "ds" not in data or data.empty:
            raise ValueError("Expected a nonempty score stream with ds")
        # A standalone score has no corresponding prediction. Reuse the
        # forecast time checks, then discard the placeholder fields.
        stream = data.assign(
            model="scores",
            actual=0.0,
            prediction=0.0,
            origin=data.get("origin", data["ds"]),
            horizon=data.get("horizon", 1),
        )
        rows = _released(stream, "scores", as_of).drop(
            columns=["model", "actual", "prediction"]
        )
    if rows.duplicated([*_TARGET, "horizon"]).any():
        raise ValueError("Duplicate targets at the same horizon")
    return rows


def _scores(rows: pd.DataFrame, rule: Detector) -> np.ndarray:
    """Computes one score per released row, preserving missing scores."""
    if rule.column is not None:
        if rule.column not in rows:
            raise ValueError(f"Missing score column {rule.column}")
        values = rows[rule.column]
        result = np.full(len(rows), np.nan)
        observed = values.dropna()
        if len(observed):
            result[observed.index] = _arrays.numeric(
                observed.to_numpy(), (len(observed),), rule.column
            )
        return result
    if "actual" not in rows:
        raise ValueError("Standalone detectors require a score column")
    errors = rows["actual"].to_numpy(float) - rows["prediction"].to_numpy(float)
    if rule.score == "residual":
        return errors
    if rule.score == "shortfall":
        return -errors
    return np.abs(errors)


def _fit(
    history: np.ndarray, value: float, method: str, cutoff: float
) -> tuple[float, float]:
    """Returns the score and fitted upper threshold for one observation."""
    if method == "isolation_forest":
        return _score(history, value, cutoff)
    if method == "quantile":
        threshold = np.quantile(history, cutoff)
    elif method == "iqr":
        low, high = np.quantile(history, [0.25, 0.75])
        threshold = high + cutoff * (high - low)
    else:
        center = np.median(history)
        deviation = np.median(np.abs(history - center))
        threshold = center + cutoff * 1.4826 * deviation
    return value, threshold


def _evaluate(
    rows: pd.DataFrame, targets: pd.Index, rule: Detector
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits per series and lead, selecting training rows by release time."""
    values = _scores(rows, rule)
    cutoff = _parameter(rule.method, rule.cutoff)
    totals = np.zeros(len(rows), dtype=int)
    if rule.method == "fixed":
        return values[targets], np.full(len(targets), cutoff), totals[targets]

    scores = np.full(len(rows), np.nan)
    thresholds = np.full(len(rows), np.nan)
    selected = np.zeros(len(rows), dtype=bool)
    selected[targets] = True
    ordered = rows.sort_values(["available_at", "ds", "origin"])
    for _, group in ordered.groupby(["unique_id", "horizon"], sort=False):
        indices = group.index[selected[group.index]]
        observed = group[np.isfinite(values[group.index])]
        history = values[observed.index]
        stops = observed["available_at"].searchsorted(
            rows.loc[indices, "origin"], side="left"
        )
        for i, stop in zip(indices, stops):
            start = (
                0
                if rule.window is None
                else max(0, int(stop) - int(rule.window))
            )
            totals[i] = stop - start
            if totals[i] >= rule.min_history and np.isfinite(values[i]):
                scores[i], thresholds[i] = _fit(
                    history[start:stop], values[i], rule.method, cutoff
                )
    return scores[targets], thresholds[targets], totals[targets]


def _quorum(vote: str | int, size: int) -> int:
    """Translates voting rules to the number required for a positive."""
    if isinstance(vote, str):
        rules = {"any": 1, "majority": size // 2 + 1, "all": size}
        if vote not in rules:
            raise ValueError("Expected any, majority, all or an integer vote")
        return rules[vote]
    required = _validation.positive(vote, "vote")
    if required > size:
        raise ValueError("vote exceeds detector count")
    return required


def detect(
    backtest: pd.DataFrame,
    detectors: abc.Mapping[str, Detector],
    *,
    model: str | None = None,
    vote: str | int = "majority",
    as_of: _Cutoff | None = None,
) -> pd.DataFrame:
    """Flags anomalies using only scores released before each origin.

    Args:
        backtest: Forecast backtest or a score stream with unique_id, ds,
            available_at and numeric score columns. For streams, origin
            defaults to ds and horizon to one.
        detectors: Mapping of distinct detector names to configurations.
        model: Required for backtests. Omit for standalone scores.
        vote: Required positive votes as a count, any, majority or all.
        as_of: Optional exclusive cutoff on release times in UTC.

    Returns:
        Latest released forecast per series and target, with each detector's
        score, threshold, history count and flag, vote counts, and a nullable
        is_anomaly decision. Abstentions leave a decision missing if resolving
        them could change the vote.

    Raises:
        ValueError: Invalid input data, options or numeric overflow.
    """
    if not isinstance(detectors, abc.Mapping) or not detectors:
        raise ValueError("Expected a nonempty mapping of detectors")
    for name, rule in detectors.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name == "combined"
            or not isinstance(rule, Detector)
        ):
            raise ValueError(
                "Expected named Detector objects, excluding combined"
            )
    required = _quorum(vote, len(detectors))
    rows = _rows(backtest, model, as_of)
    reserved = {"n_votes", "n_available", "is_anomaly"}
    for name in detectors:
        reserved.update(
            (f"score_{name}", f"threshold_{name}", f"n_history_{name}")
        )
    if reserved.intersection(rows) or any(
        str(column).startswith("flag_") for column in rows
    ):
        raise ValueError("Output columns already exist")
    targets = (
        rows.sort_values(["ds", "unique_id", "origin"])
        .drop_duplicates(_TARGET, keep="last")
        .index
    )
    result = rows.loc[targets].reset_index(drop=True)
    votes = np.zeros(len(result), dtype=int)
    available = np.zeros(len(result), dtype=int)
    outputs = {}
    for name, rule in detectors.items():
        try:
            with np.errstate(over="raise", invalid="raise"):
                scores, thresholds, totals = _evaluate(rows, targets, rule)
        except FloatingPointError as error:
            raise ValueError(f"Numeric overflow for detector {name}") from error
        known = np.isfinite(scores) & np.isfinite(thresholds)
        positive = scores > thresholds
        votes += positive & known
        available += known
        flags = pd.array(positive, dtype="boolean")
        flags[~known] = pd.NA
        outputs[f"score_{name}"] = scores
        outputs[f"threshold_{name}"] = thresholds
        outputs[f"n_history_{name}"] = totals
        outputs[f"flag_{name}"] = flags
    decision = pd.array(votes >= required, dtype="boolean")
    possible = votes + len(detectors) - available
    decision[(votes < required) & (possible >= required)] = pd.NA
    output = pd.DataFrame(outputs).assign(
        n_votes=votes, n_available=available, is_anomaly=decision
    )
    return pd.concat([result, output], axis=1)
