# SPDX-License-Identifier: SUL-1.0
"""Named lineups of models that forecast ranges."""

import pandas as pd
from sklearn import ensemble

from falak_ml import _other_names
from falak_ml.forecast import _count_distributions
from falak_ml.forecast import _local_distributions
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import _pretrained_presets as pretrained
from falak_ml.forecast import _statistical_distributions as statistical
from falak_ml.forecast.baseline_quantiles import baseline_quantiles
from falak_ml.forecast.forest_distribution import forest_quantiles
from falak_ml.forecast.forest_distribution import forest_samples
from falak_ml.forecast.probabilistic import quantile_regression
from falak_ml.forecast.smoothing_distribution import auto_ets_samples
from falak_ml.forecast.theta_distribution import theta_quantiles
from falak_ml.forecast.training_budget import TrainingBudget
from falak_ml.forecast.transforms import transform

# Shape of the boosted trees in a preset, and the most rows each model of a
# strategy learns from. A stacked model shares its rows among all leads.
_LEAVES = 8
_LEAF_ROWS = 5
_ROWS = {"direct": 20_000, "stacked": 100_000, "recursive": 20_000}
# Lags and window of a regression where the history is long enough.
_LAGS = (1, 2, 7)
_WINDOW = 7
# Latest values that the masked model sees next to those of past cycles.
_RECENT = 16
# Fewest rows for Theta and exponential smoothing.
_LOCAL = 4
# Most leads for which the best presets train a model of each one.
_LEADS = 48


def _small_trees(level):
    """Boosts trees of a few leaves, whose time hardly grows with the rows."""
    return ensemble.HistGradientBoostingRegressor(
        loss="quantile",
        quantile=level,
        max_leaf_nodes=_LEAVES,
        min_samples_leaf=_LEAF_ROWS,
        early_stopping=False,
        random_state=0,
    )


def _inputs(room):
    """Shortens the lags of each strategy, and drops one that has no rows."""
    oldest = dict.fromkeys(_ROWS, _WINDOW)
    if room is not None:
        oldest.update(
            direct=room.multi_step,
            stacked=room.multi_step,
            recursive=room.one_step,
        )
    return {
        strategy: dict(
            lags=tuple(lag for lag in _LAGS if lag <= most),
            windows=(_WINDOW,) if most >= _WINDOW else (),
        )
        for strategy, most in oldest.items()
        if most >= 1
    }


def _boosted(levels, room, strategies=("direct", "stacked")):
    """Names each quantile regression after its multi-step strategy."""
    inputs = _inputs(room)
    return {
        strategy: quantile_regression(
            levels,
            strategy=strategy,
            estimator_factory=_small_trees,
            training_budget=TrainingBudget(max_num_samples=_ROWS[strategy]),
            **inputs[strategy],
        )
        for strategy in strategies
        if strategy in inputs
    }


def _masked(levels, options, data, room):
    """Trains one row per date, whose lags end where a forecast would start.

    The trees see inputs known ahead next to the sales of the same date. Lags
    near past cycles take up to half of the history.
    """
    dates = pd.Series(pd.to_datetime(data["ds"]).unique()).sort_values()
    rows = len(dates) if room is None else room.multi_step
    if rows < 1:
        return {}
    lags = {*range(1, _RECENT + 1)}
    lags |= {*_predictor_presets.cycles(options["freq"], rows // 2)}
    # Weeks or months of less than a year can't show what a season does.
    week, year = pd.Timedelta(7, "D"), pd.Timedelta(365, "D")
    blind = dates.diff().median() >= week and dates.diff().sum() < year
    model = quantile_regression(
        levels,
        strategy="masked",
        estimator_factory=_small_trees,
        lags=tuple(sorted(lag for lag in lags if lag <= rows)),
        calendar=not blind,
        max_samples=_ROWS["stacked"],
    )
    return {"masked": transform(model, scale="mean_abs")}


def _forests(levels, room):
    """Contrasts leaf quantiles with recursive draws from the leaves."""
    inputs = _inputs(room)
    models = {}
    if "direct" in inputs:
        models["forest_quantiles"] = forest_quantiles(
            levels, **inputs["direct"]
        )
    if "recursive" in inputs:
        models["forest_samples"] = forest_samples(
            samples=64, **inputs["recursive"]
        )
    return models


def _regressions(levels, options, data, room):
    """Adds the masked model to those that learn one row per lead."""
    masked = _masked(levels, options, data, room)
    return _boosted(levels, room) | masked


def _trees(levels, options, data, room):
    """Combines every boosted and forest model."""
    return (
        _regressions(levels, options, data, room)
        | _forests(levels, room)
        | _boosted(levels, room, ("recursive",))
    )


_TREES = {
    "boosted": _regressions,
    "forest": lambda levels, options, data, room: _forests(levels, room),
    "all": _trees,
}
_PRESETS = {
    "local": _local_distributions.lineup,
    "statistical": statistical.lineup,
    "counts": _count_distributions.lineup,
}


def _classics(levels, period, room):
    """Returns Theta and exponential smoothing if they have enough rows."""
    if room is not None and room.one_step < _LOCAL - 1:
        return {}
    recent = _predictor_presets.local_rows(period)
    return {
        "theta": theta_quantiles(
            period=period,
            decomposition="additive",
            max_history=recent,
            quantiles=levels,
        ),
        "ets": auto_ets_samples(
            period=period, max_history=recent, quantiles=levels
        ),
    }


def _pretrained(preset, levels, options, data, room):
    """Compares pinned pretrained weights with models of the target alone."""
    period = _predictor_presets.season(options["freq"])
    method = "naive" if period == 1 else "seasonal_naive"
    season = None if period == 1 else period
    models = {
        method: baseline_quantiles(method, period=season, quantiles=levels)
    }
    if preset in ("pretrained_ensemble", "best"):
        models |= _classics(levels, period, room)
        # A model per lead takes hours for the next 288 periods of five minutes.
        few = max(options["horizon"]) <= _LEADS
        models |= _boosted(levels, room, ("direct" if few else "stacked",))
        models |= _masked(levels, options, data, room)
    if preset != "best" or pretrained.available():
        series = data["unique_id"].nunique() if "unique_id" in data else 1
        models[pretrained.NAME] = pretrained.model(
            preset, series, quantiles=levels, covariates=bool(options["known"])
        )
    return models


def build(preset, levels, options, data, room):
    """Builds one of the named lineups.

    Args:
        preset: Name of the lineup.
        levels: Probabilities to forecast.
        options: Horizon, frequency and inputs of the search.
        data: Panel, whose number of series decides how weights are used.
        room: Longest lags that fit the history, or None for the usual ones.

    Returns:
        Models by name, in the order in which they are tried.
    """
    if pretrained.leads(preset):
        return _pretrained(preset, levels, options, data, room)
    names = (*_TREES, *_PRESETS, *pretrained.PRESETS)
    if not isinstance(preset, str) or preset not in names:
        advice = _other_names.preset(preset)
        raise ValueError(f"Expected preset in {names}.{advice}")
    if preset in _PRESETS:
        return _PRESETS[preset](levels)
    models = _TREES[preset](levels, options, data, room)
    if not models:
        leads = options["horizon"][-1]
        raise ValueError(
            "The shortest history has too few rows to learn "
            f"{leads} steps ahead. Forecast fewer steps or try preset local."
        )
    return models
