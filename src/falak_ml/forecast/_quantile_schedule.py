# SPDX-License-Identifier: SUL-1.0
"""Shared quantile search schedule for fresh and restored runs."""

import dataclasses

import numpy as np

from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _predictor_validation
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast.fitted import _training_leads


@dataclasses.dataclass(frozen=True)
class Room:
    """The oldest lag that fits into the history of every series and date.

    Attributes:
        one_step: For a model that forecasts one period and repeats itself.
        multi_step: For a model that learns all leads. It gives up the leads.
    """

    one_step: int
    multi_step: int


def config(
    *,
    horizon,
    windows,
    quantiles,
    step,
    freq,
    known,
    past,
    static,
    categorical,
    max_history,
    average,
    horizon_weight,
    ensemble,
    by,
    min_samples,
    prefer=None,
):
    """Validates both fresh and restored schedules."""
    if isinstance(horizon, (str, bytes)):
        raise ValueError("Expected a step count or increasing leads")
    leads = _training_leads(horizon, "direct")
    weights = _lead_weights.validate(horizon_weight, leads[-1])
    windows = _validation.positive(windows, "windows")
    if not isinstance(average, str) or average not in ("micro", "macro"):
        raise ValueError("Expected average='micro' or 'macro'")
    if not isinstance(ensemble, bool) and not (
        isinstance(ensemble, str) and ensemble in ("boosted", "pooled")
    ):
        raise ValueError(
            "Expected a boolean ensemble flag, 'boosted' or 'pooled'"
        )
    by = _blends_grid.labels(by, "by")
    if not set(by).issubset({"horizon", "unique_id"}):
        raise ValueError("Group by horizon, unique_id or both")
    min_samples = _validation.positive(min_samples, "min_samples")
    probabilities = _validation.levels(quantiles)
    if probabilities is None:
        raise ValueError("Specify quantiles")
    levels = tuple(sorted(probabilities.tolist()))
    options = {
        "horizon": leads,
        "freq": freq,
        "known": _blends_grid.labels(known, "known"),
        "past": _blends_grid.labels(past, "past"),
        "static": _blends_grid.labels(static, "static"),
        "categorical": _blends_grid.labels(categorical, "categorical"),
        "max_history": max_history,
    }

    return (
        levels,
        options,
        dict(
            windows=windows,
            step=step,
            average=average,
            horizon_weight=weights,
            ensemble=ensemble,
            by=by,
            min_samples=min_samples,
            prefer=prefer,
        ),
    )


def _observed(source, freq, known):
    """Returns the checked rows with a value, in the order of the dates."""
    rows = panel.prepare(
        source, freq=freq, known=known, allow_unequal_starts=True
    ).all_rows
    return rows.loc[rows["y"].notna()]


def room(source, options, policy):
    """Measures the shortest released history at each past date and the next.

    Args:
        source: Panel whose series end together.
        options: Horizon, inputs and history limit of the search.
        policy: Number of past dates and the step between them.

    Returns:
        The oldest lags that leave at least one row per series to learn from.
    """
    rows = _observed(source, options["freq"], options["known"])
    horizon = options["horizon"][-1]
    dates = np.sort(rows["ds"].unique())
    # The next date itself is unknown, but all that counts is what came before.
    dates = np.append(dates, dates[-1:] + (dates[-1:] - dates[-2:-1]))
    first = len(dates) - 1 - horizon
    past = first - np.arange(policy["windows"]) * (policy["step"] or horizon)
    ids = rows["unique_id"]
    released = rows.groupby("unique_id")["available_at"].cummax()
    one_step, multi_step = [], []
    for origin in dates[np.append(past[past > 0], len(dates) - 1)]:
        started = rows["ds"] < origin
        known = (started & (released < origin)).groupby(ids).sum()
        waiting = started.groupby(ids).sum() - known
        if options["max_history"] is not None:
            known = known.clip(upper=options["max_history"] - waiting)
        one_step.append(known.min() - 1)
        # Values that arrive late lengthen the way to the last lead.
        multi_step.append((known - waiting).min() - horizon)
    return Room(int(min(one_step)), int(min(multi_step)))


def resolve(source, schedule, reserve=0):
    """Counts automatic windows from the released history, then validates."""
    choice = schedule["windows"]
    if not isinstance(choice, str) or choice != "auto":
        return config(**schedule)
    horizon = _training_leads(schedule["horizon"], "direct")[-1]
    step = schedule["step"]
    spacing = horizon if step is None else _validation.positive(step, "step")
    count = _predictor_validation.available(
        _observed(source, schedule["freq"], schedule["known"]),
        horizon,
        spacing,
        reserve,
    )
    return config(**dict(schedule, windows=count))
