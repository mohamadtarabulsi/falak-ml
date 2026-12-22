# SPDX-License-Identifier: SUL-1.0
"""Rolling signed-error corrections for complete forecast quantile grids."""

from collections import abc
import fractions

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast.asymmetric import _history
from falak_ml.forecast.distribution import _matrix
from falak_ml.forecast.distribution import _models
from falak_ml.forecast.distribution import distribution_scores
from falak_ml.forecast.ranking import check_training_time
from falak_ml.forecast.scoring import _radii
from falak_ml.forecast.scoring import _values


def _panels(frame, *, history):
    """Checks complete grids and the release log shared by all models."""
    panels = {}
    for model in _models(frame):
        if "quantile" not in model:
            raise ValueError("Expected quantile forecasts")
        observed = history or bool({"actual", "available_at"} & set(model))
        dates, levels, values = _matrix(model, history=observed)
        check_training_time(dates)
        for key in ("horizon", "origin"):
            if dates.duplicated(["unique_id", "ds", key]).any():
                raise ValueError(f"Repeated target date at the same {key}")
        panels[dates["model"].iat[0]] = dates, levels, values
    if "actual" in frame:
        rows = pd.concat(
            [item[0] for item in panels.values()], ignore_index=True
        )
        _history(rows.assign(prediction=0.0))
        _values(rows, "actual")
    return panels


def _schedule(source, target, releases, origins, stride):
    """Groups queries sharing the same stride relative to their last release."""
    keys = ("unique_id", "horizon")
    groups = scoring.positions(source, keys)
    for key, rows in scoring.positions(target, keys).items():
        if key not in groups:
            continue
        indices = groups[key]
        # The matrices are already sorted by origin, which breaks release ties.
        indices = indices[np.lexsort((indices, releases[indices]))]
        stops = np.searchsorted(releases[indices], origins[rows], side="left")
        rows = rows[stops > 0]
        if rows.size == 0:
            continue
        step = min(stride, len(indices))
        latest = stops[stops > 0] - 1
        phases = latest % step
        order = np.argsort(phases)
        changes = np.flatnonzero(np.diff(phases[order])) + 1
        for block in np.split(order, changes):
            phase = phases[block[0]]
            yield indices[phase::step], rows[block], indices[latest[block]]


def _adjustments(releases, errors, origins, levels, window):
    """Uses outward finite-sample ranks and the usual sample median."""
    offsets = np.empty((len(origins), len(levels)))
    counts = np.zeros(len(origins), dtype=int)
    for col, probability in enumerate(levels):
        level = fractions.Fraction(str(probability))
        if level <= 0.5:
            reflected, counts = _radii(
                releases, -errors[:, col], origins, 1 - level, window
            )
            offsets[:, col] = -reflected
        if level >= 0.5:
            upper, counts = _radii(
                releases, errors[:, col], origins, level, window
            )
            if level == 0.5:
                offsets[:, col] = offsets[:, col] / 2 + upper / 2
            else:
                offsets[:, col] = upper
    return offsets, counts


def _apply(history, forecasts, *, window, stride, min_count):
    """Applies one model's signed corrections without mixing series or leads."""
    source, levels, past = history
    target, _, raw = forecasts
    releases = source["available_at"].dt.as_unit("ns").array.asi8
    origins = target["origin"].dt.as_unit("ns").array.asi8
    errors = _values(source, "actual")[:, None] - past
    offsets = np.full_like(raw, np.nan)
    counts = np.zeros(len(target), dtype=int)
    end = np.full(
        len(target), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"
    )
    for selected, rows, latest in _schedule(
        source, target, releases, origins, stride
    ):
        end[rows] = releases[latest].astype("datetime64[ns]")
        offsets[rows], counts[rows] = _adjustments(
            releases[selected], errors[selected], origins[rows], levels, window
        )
    ready = (counts >= min_count) & np.isfinite(offsets).all(axis=1)
    offsets[~ready] = np.nan
    adjusted = raw.copy()
    adjusted[ready] += offsets[ready]
    crossed = (adjusted[:, 1:] < adjusted[:, :-1]).any(axis=1)
    adjusted[crossed] = np.sort(adjusted[crossed], axis=1)
    dates = target.assign(
        calibrated=ready,
        n_calibration=counts,
        calibration_end=end,
        rearranged=crossed,
    )
    return _distributions.expand(dates, "quantile", levels).assign(
        raw_prediction=raw.ravel(),
        offset=offsets.ravel(),
        prediction=adjusted.ravel(),
    )


def recalibrate_quantiles(
    history: pd.DataFrame,
    targets: pd.DataFrame | None = None,
    *,
    window: int | None = None,
    stride: int = 1,
    min_count: int = 1,
) -> pd.DataFrame:
    """Corrects each model's forecast quantiles from previously released errors.

    Args:
        history: Historical quantile output from probabilistic, with actuals
            and available_at. Supply forecasts made out of sample.
        targets: Optional later quantile forecasts. When omitted, walk forward
            over history itself. When supplied, only history can contribute
            errors and its last target date must precede every new origin.
        window: Most recent eligible errors to keep per model, series and
            horizon after applying stride. Defaults to all.
        stride: Keep the latest release strictly before each origin, then
            every stride releases going backward. Ties use forecast origin.
        min_count: Minimum selected errors before applying any corrections.

    Returns:
        A long grid with raw_prediction, signed offset before rearrangement,
        final prediction, calibrated, rearranged, n_calibration and the latest
        selected release calibration_end. If any required rank is missing,
        the whole forecast remains raw and its offsets are missing.
    """
    stride = _validation.positive(stride, "stride")
    min_count = _validation.positive(min_count, "min_count")
    if window is not None:
        window = _validation.positive(window, "window")
        if min_count > window:
            raise ValueError("min_count exceeds window")
    source = _panels(history, history=True)
    if window is not None:
        window = min(window, len(history))
    destination = source
    if targets is not None:
        destination = _panels(targets, history=False)
        if history["ds"].max() >= targets["origin"].min():
            raise ValueError("History dates must precede all target origins")
    results = []
    for model, grid in destination.items():
        if model not in source or not np.array_equal(source[model][1], grid[1]):
            raise ValueError(
                "Expected a matching historical model and quantiles"
            )
        try:
            with np.errstate(over="raise", invalid="raise"):
                results.append(
                    _apply(
                        source[model],
                        grid,
                        window=window,
                        stride=stride,
                        min_count=min_count,
                    )
                )
        except FloatingPointError as error:
            raise ValueError("Recalibration exceeds float64 range") from error
    return pd.concat(results, ignore_index=True)


def recalibration_scores(
    frame: pd.DataFrame, *, by: abc.Sequence[str] = ()
) -> pd.DataFrame:
    """Compares raw and corrected quantiles on the same eligible outcomes.

    Args:
        frame: Historical recalibrate_quantiles result, with observed outcomes.
        by: Additional grouping by unique_id or horizon.

    Returns:
        Per-model and per-quantile counts, pinball loss, coverage (fraction
        at or below the forecast), raw counterparts and pinball_gain (raw
        loss minus corrected loss). Cold starts are excluded from both.
    """
    _panels(frame, history=True)
    keys = ["model", "unique_id", "origin", "horizon"]
    if not {"calibrated", "raw_prediction", "calibration_end"} <= set(frame):
        raise ValueError("Expected recalibrated forecasts")
    ready = frame["calibrated"]
    if (
        ready.dtype.kind != "b"
        or ready.isna().any()
        or frame.groupby(keys, observed=True)["calibrated"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise ValueError("Expected one boolean calibrated flag per forecast")
    if not ready.any():
        raise ValueError("No calibrated forecasts to score")
    rows = frame.loc[ready]
    end = rows["calibration_end"]
    if (
        end.dtype.kind != "M"
        or end.dt.tz is not None
        or not (end < rows["origin"]).all()
    ):
        raise ValueError("Calibration releases must precede origin")
    scores = distribution_scores(rows, by=by)
    raw = distribution_scores(
        rows.assign(prediction=rows["raw_prediction"]), by=by
    )
    return scores.assign(
        raw_pinball=raw["pinball"],
        raw_coverage=raw["coverage"],
        pinball_gain=raw["pinball"] - scores["pinball"],
    )
