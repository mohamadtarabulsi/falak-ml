# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon timeseries/configs/predictor_presets.py,
# timeseries/configs/hyperparameter_presets.py
# and timeseries/predictor.py. Changes: use released-history limits, Falak
# recipes and distinct forecast dates for automatic validation refits.
"""Build predictor portfolios from histories available at validation time."""

from typing import Literal

import pandas as pd

from falak_ml import _other_names
from falak_ml.forecast import _lineup_rows
from falak_ml.forecast import _origins
from falak_ml.forecast import _pretrained_presets as pretrained
from falak_ml.forecast import _ragged
from falak_ml.forecast import _validation
from falak_ml.forecast import catalog
from falak_ml.forecast.calendar_lags import seasonal_period

Refit = bool | int | Literal["auto", "preset"]

_HIGH = ("high_quality", "best_quality")
_QUALITY = ("medium_quality", *_HIGH)
# Each pretrained preset extends the local models of another preset.
_BASES = {
    "pretrained_fast": "fast",
    "pretrained": "fast",
    "pretrained_ensemble": "high_quality",
    "best": "high_quality",
}
# These presets choose their validation dates and refits automatically.
AUTOMATIC = ("best_quality", "best")
_NAMES = (
    "fast",
    "balanced",
    "comprehensive",
    "neural",
    *_QUALITY,
    *_BASES,
)

# Most periods that a model of one series learns from in a preset. More of them
# take long and rarely help, because a level and a season change over time.
_LOCAL_ROWS = 2_500


class NoAvailableModels(ValueError):
    """No candidate remains at these origins after applying history limits."""


def cadence(choice, preset, windows, cutoffs):
    """Converts automatic cadence to a number of distinct forecast dates."""
    if not isinstance(choice, str):
        return choice
    if choice == "preset":
        choice = (
            "auto" if isinstance(preset, str) and preset in AUTOMATIC else True
        )
    if choice == "auto":
        total_windows = _origins.distinct(windows, cutoffs)
        return int(round(total_windows**0.5))
    return choice


def season(freq):
    """Returns the steps in one cycle, or 1 for frequencies without one."""
    try:
        return seasonal_period(freq)
    except ValueError:
        # The panel supports more offset types than the period dictionary.
        return 1


def local_rows(period: int) -> int:
    """Returns the latest periods that models of one series learn from."""
    return max(_LOCAL_ROWS, 3 * period)


def _released(frame: pd.DataFrame, requests: pd.DataFrame) -> pd.Series:
    """Counts the rows of each series released before each requested date."""
    rows = frame[["unique_id", "released_at"]].assign(
        count=frame.groupby("unique_id").cumcount() + 1
    )
    found = pd.merge_asof(
        requests[["unique_id", "origin"]]
        .reset_index(names="row")
        .sort_values("origin"),
        rows.sort_values("released_at", kind="stable"),
        left_on="origin",
        right_on="released_at",
        by="unique_id",
        allow_exact_matches=False,
    )
    return found.set_index("row")["count"].fillna(0).astype(int).sort_index()


def _limits(config, history, windows, step, cutoffs):
    """Bounds lookback using released prefixes at every requested date."""
    count = _origins.windows(windows, step, cutoffs)
    horizon = config.horizon
    spacing = horizon if step is None else _validation.positive(step, "step")
    frame, _ = _ragged.checked_history(
        history,
        config.freq,
        config.known,
        config.static,
        config.categorical,
        config.past,
        sample_weight=config.sample_weight,
    )
    requests = _origins.schedule(frame, horizon, count, spacing, cutoffs)
    # Bound lookback separately for recursive and multi-step models. A
    # reporting delay can grow between folds, increasing the longest lead
    # even if the released prefix never shrinks.
    longest = int(frame.groupby("unique_id").size().min())
    sizes = _released(frame, requests)
    minimum = min(longest, int(sizes.min()))
    multi = min(longest, int((2 * sizes - requests["n_train"]).min()))
    if minimum < 1:
        raise ValueError("Insufficient released history at the first origin")
    return minimum, multi


def _locals(config, minimum, period, preset):
    if config.known_by_horizon or config.sample_weight:
        return {}
    choices = {"naive": catalog.model("naive")}
    if 1 < period <= minimum:
        choices["seasonal"] = catalog.model("seasonal", period=period)
    if minimum < 4 or preset == "fast":
        return choices
    recent = local_rows(period)
    theta = dict(period=period, decomposition="additive", max_history=recent)
    if preset == "medium_quality":
        choices["ets"] = catalog.model("ets")
        choices["theta"] = catalog.model("auto_theta", model="STM", **theta)
    elif preset in _HIGH:
        choices["auto_ets"] = catalog.model(
            "auto_ets", period=period, max_history=recent
        )
        choices["dynamic_theta"] = catalog.model(
            "auto_theta", model="DOTM", **theta
        )
    else:
        choices["auto_theta"] = catalog.model(
            "auto_theta", decomposition="additive"
        )
    return choices


def _options(config, limit, period):
    """Limits lags to the released history and skips cycles without dates."""
    lags = {1, 2, 7, period}
    return dict(
        lags=tuple(sorted(lag for lag in lags if lag <= limit)),
        windows=(7,) if limit >= 7 else (),
        calendar=not config.freq.endswith("ns"),
    )


def _pooled(config, preset, limit, direct_limit, period, stacked):
    """Builds eligible pooled models after accounting for reporting delays."""
    options = _options(config, limit, period)
    defaults = config.defaults(**options)
    choices = {"ridge": defaults["ridge"]}
    if preset == "fast":
        return choices
    choices["extra_trees"] = defaults["extra_trees"]
    strategy = "stacked" if stacked else "recursive"
    choices["hist_boosting"] = _lineup_rows.slow(
        "hist_boosting", strategy=strategy, **options
    )
    if preset == "comprehensive":
        for name in ("boosting", "random_forest"):
            choices[name] = _lineup_rows.slow(
                name, strategy=strategy, **options
            )
    if (
        preset in ("comprehensive", *_QUALITY)
        and direct_limit >= 1
        and config.horizon > 1
    ):
        direct = _options(config, direct_limit, period)
        choices["direct_ridge"] = catalog.model(
            "ridge", strategy="direct", **direct
        )
        if preset in _HIGH:
            choices["direct_hist_boosting"] = _lineup_rows.slow(
                "hist_boosting", strategy="direct", **direct
            )
    if preset == "neural":
        context = min(28, limit)
        for name in ("dlinear", "gru"):
            choices[name] = catalog.model(name, context=context, epochs=10)
    return choices


def _published(config, preset, choices, history, cutoffs):
    """Extends a preset with a pretrained candidate for the same inputs."""
    if config.known_by_horizon or config.sample_weight:
        if preset == "best":
            return choices
        raise ValueError(
            "Pretrained candidates cannot use known_by_horizon or sample_weight"
        )
    if preset == "best" and not pretrained.available():
        return choices
    # A joint forecast needs the same dates for all series.
    separate = isinstance(cutoffs, pd.DataFrame)
    series = 1 if separate else history["unique_id"].nunique()
    choices[pretrained.NAME] = pretrained.model(
        preset, series, covariates=bool(config.known or config.past)
    )
    return choices


def _usual(config, minimum, limit, period):
    """Builds the candidates of a fit without a preset."""
    # With two full cycles, one of them is left to learn from.
    cycle = period if limit >= 2 * period else 1
    models = config.defaults(**_options(config, limit, cycle))
    # Prices are hard to beat with anything but their last value.
    return models | _locals(config, minimum, period, "fast")


def _lineup(config, minimum, multi, preset):
    """Builds the candidates that this many released rows allow."""
    stacked = bool(config.past or config.known_by_horizon)
    limit = multi - config.horizon if stacked else minimum - 1
    period = season(config.freq)
    if preset is None and limit >= 1:
        return _usual(config, minimum, limit, period)

    choices = _locals(config, minimum, period, preset or "fast")
    if limit >= 1:
        direct_limit = multi - config.horizon
        choices.update(
            _pooled(config, preset, limit, direct_limit, period, stacked)
        )
    return choices


def recipes(config, history, windows, step, cutoffs, preset, *, later=()):
    """Selects candidates without inspecting validation scores or targets."""
    if preset is not None and (
        not isinstance(preset, str) or preset not in _NAMES
    ):
        advice = _other_names.preset(preset)
        raise ValueError(f"Expected preset in {_NAMES}.{advice}")
    if preset == "neural" and config.known_by_horizon:
        raise ValueError("Neural candidates cannot use known_by_horizon")
    if preset in _BASES:
        choices = recipes(
            config,
            history,
            windows,
            step,
            cutoffs,
            _BASES[preset],
            later=later,
        )
        if _BASES[preset] == "fast":
            choices.pop("ridge", None)
        return _published(config, preset, choices, history, cutoffs)
    minimum, multi = _limits(config, history, windows, step, cutoffs)
    # A longer reporting delay in a later blend or calibration fold can
    # require leads that were never needed during model selection.
    for data, count in later:
        if count:
            size, capacity = _limits(config, data, count, None, None)
            minimum = min(minimum, size)
            multi = min(multi, capacity)
    choices = _lineup(config, minimum, multi, preset)
    if not choices or preset == "neural" and "gru" not in choices:
        raise NoAvailableModels("Insufficient released history for preset")
    return choices


def absent(config, preset, models):
    """Lists the models of a preset that a longer history would add.

    The seasonal baseline is left out, since it needs a whole cycle.
    """
    ample = config.horizon + 4
    choices = _lineup(config, ample, ample, _BASES.get(preset, preset))
    if _BASES.get(preset) == "fast":
        choices.pop("ridge")
    return [name for name in choices if name not in {*models, "seasonal"}]


def enough(config, preset):
    """Counts the released rows that let every model of a preset compete."""
    base = _BASES.get(preset, preset)
    rows = 1
    while absent(config, preset, _lineup(config, rows, rows, base)):
        rows += 1
    return rows


def names(preset):
    """Includes conditional members that may be absent on short histories."""
    if preset in _BASES:
        unused = {"ridge"} if _BASES[preset] == "fast" else set()
        return names(_BASES[preset]) - unused | {pretrained.NAME}
    members = {"naive", "seasonal", "ridge"}
    if preset == "fast":
        return members
    members.update(("extra_trees", "hist_boosting"))
    if preset == "medium_quality":
        members.update(("ets", "theta", "direct_ridge"))
    elif preset in _HIGH:
        members.update(
            (
                "auto_ets",
                "dynamic_theta",
                "direct_ridge",
                "direct_hist_boosting",
            )
        )
    else:
        members.add("auto_theta")
    if preset == "neural":
        members.update(("dlinear", "gru"))
    if preset == "comprehensive":
        members.update(("boosting", "random_forest", "direct_ridge"))
    return members
