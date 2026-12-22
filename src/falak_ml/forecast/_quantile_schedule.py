# SPDX-License-Identifier: SUL-1.0
"""Shared quantile search schedule for fresh and restored runs."""

from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _predictor_validation
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast.fitted import _training_leads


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


def resolve(source, schedule, reserve=0):
    """Counts automatic windows from the released history, then validates."""
    choice = schedule["windows"]
    if not isinstance(choice, str) or choice != "auto":
        return config(**schedule)
    horizon = _training_leads(schedule["horizon"], "direct")[-1]
    step = schedule["step"]
    spacing = horizon if step is None else _validation.positive(step, "step")
    rows = panel.prepare(
        source,
        freq=schedule["freq"],
        known=schedule["known"],
        allow_unequal_starts=True,
    ).all_rows
    count = _predictor_validation.available(
        rows.loc[rows["y"].notna()],
        horizon,
        spacing,
        reserve,
    )
    return config(**dict(schedule, windows=count))
