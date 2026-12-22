# SPDX-License-Identifier: SUL-1.0
"""Compare published forecasts with series priorities on staggered calendars."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _score_grid
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _Cutoff
from falak_ml.forecast.distribution import distribution_rows
from falak_ml.forecast.evaluation import (
    _COLUMNS,
    _KEYS,
    _distribution,
    _levels,
    _metrics,
)
from falak_ml.forecast.scoring import _values
from falak_ml.forecast.wis import interval_scores


def _rows(frame, quantiles, levels):
    """Reduces one frame to point errors and applicable distribution losses."""
    frame = frame.reset_index(drop=True)
    frame.attrs.clear()
    if "sample" in frame or "quantile" in frame:
        rows = pd.concat(_distribution(frame, quantiles), ignore_index=True)
        if "sample" in frame:
            sample = distribution_rows(frame)
            rows = rows.merge(
                sample[[*_KEYS, "crps", "brier"]],
                on=_KEYS,
                validate="one_to_one",
            )
        if levels is not None:
            intervals = interval_scores(frame, levels=levels)
            rows = rows.merge(
                intervals[[*_KEYS, "wis"]], on=_KEYS, validate="one_to_one"
            )
    else:
        scoring.check_times(frame, history=True)
        rows = frame[_COLUMNS].assign(loss=np.nan)
    rows.attrs.clear()
    for name in ("actual", "reference", "prediction"):
        rows[name] = _values(rows, name)
    return rows


def _comparison(frames, levels, baseline):
    """Checks per-origin references and pairs a benchmark with each outcome."""
    quantiles = _levels(frames)
    if levels is not None and not any(
        "sample" in frame or "quantile" in frame for frame in frames
    ):
        raise ValueError("Interval levels require a distribution forecast")
    parts = [_rows(frame, quantiles, levels) for frame in frames]
    rows = pd.concat(parts, ignore_index=True)
    reference = ["unique_id", "origin"]
    if (
        rows[[*reference, "reference"]]
        .drop_duplicates()
        .duplicated(reference)
        .any()
    ):
        raise ValueError("Inconsistent reference at a forecast origin")
    if baseline is None:
        return rows
    if not isinstance(baseline, str) or baseline not in set(rows.model):
        raise ValueError("Expected a model name for baseline")
    keys = _score_grid.KEY
    base = rows.loc[rows.model == baseline, [*keys, "prediction"]]
    return rows.merge(
        base.rename(columns={"prediction": "benchmark"}),
        on=keys,
        validate="many_to_one",
    )


def _score(group):
    """Computes both pooled losses and paired absolute-error comparisons."""
    result = _metrics(group, False)
    weights = group.weight.to_numpy(dtype=np.longdouble)
    for name in ("crps", "brier", "wis"):
        if name in group:
            result[name] = float(np.average(group[name], weights=weights))
    if "benchmark" in group:
        actual = group.actual.to_numpy(dtype=np.longdouble)
        errors = np.abs(actual - group.prediction.to_numpy())
        benchmark = np.abs(actual - group.benchmark.to_numpy())
        denominator = np.average(benchmark, weights=weights)
        ratio = (
            np.average(errors, weights=weights) / denominator
            if denominator
            else np.nan
        )
        if ratio > np.finfo(float).max:
            raise ValueError("Relative MAE exceeds float64 range")
        result.update(
            relative_mae=float(ratio),
            win_rate=float(np.average(errors < benchmark, weights=weights)),
            tie_rate=float(np.average(errors == benchmark, weights=weights)),
        )
    return result


def _macro(group):
    """Averages separately calculated scores, giving each ID its priority."""
    records = []
    priorities = []
    for positions in scoring.positions(group, ("unique_id",)).values():
        series = group.iloc[positions]
        priorities.append(series.priority.iloc[0])
        records.append(_score(series))
    weights = np.asarray(priorities, dtype=np.longdouble)
    return {
        name: (
            sum(row[name] for row in records)
            if name in ("n", "n_misses")
            else float(
                np.average([row[name] for row in records], weights=weights)
            )
        )
        for name in records[0]
    }


def weighted_scores(
    frame: pd.DataFrame,
    *others: pd.DataFrame,
    series_weight: abc.Mapping[str | int, float] | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    series_average: bool = False,
    by: abc.Sequence[str] = (),
    as_of: _Cutoff | None = None,
    baseline: str | None = None,
    levels: abc.Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compares models on paired forecasts from possibly staggered series.

    Args:
        frame: Historical point, sample or quantile forecasts with reference.
        *others: Additional frames with distinct model names. All models must
            cover the same series, origins and leads. Explicit quantile grids
            must match and include the median.
        series_weight: Nonnegative priority for each ID, defaulting to one.
        horizon_weight: Nonnegative lead priorities, starting at lead one.
        series_average: Average per-series scores using series priorities.
            The default weights each observation by both priorities.
        by: Additional grouping keys from unique_id, horizon and origin.
        as_of: Score only outcomes released strictly before this UTC time.
        baseline: Model for paired relative MAE and win and tie rates.
        levels: Optional central interval coverages for WIS.

    Returns:
        One row per model and group with point and directional metrics,
        quantile losses for distributions and sample CRPS and direction
        Brier for samples. Missing metrics and undefined ratios are NaN.
        Counts denote observations with positive weight.

    Raises:
        ValueError: Invalid inputs, mismatched schedules or empty support.
    """
    if not isinstance(series_average, bool):
        raise ValueError("Expected boolean series_average")
    frames, weights = _score_grid.prepare(
        (frame, *others), series_weight, horizon_weight, as_of
    )
    try:
        with np.errstate(over="raise", invalid="raise"):
            scores = _comparison(frames, levels, baseline)
            rows = _score_grid.paired(scores, weights)
            scorer = _macro if series_average else _score
            return _score_grid.summarize(rows, by, scorer)
    except FloatingPointError as error:
        raise ValueError("Score computation exceeds numeric range") from error
