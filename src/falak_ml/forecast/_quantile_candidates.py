# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2018-2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4, timeseries/trainer/trainer.py
# (TimeSeriesTrainer.get_model_pred_dict). Modified for a single blend layer,
# staged failures and removal of incomplete candidate grids.
"""Joint rolling evaluation of paths, native quantiles and calibrated points."""

from collections import abc

import pandas as pd
from sklearn import ensemble

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _count_distributions
from falak_ml.forecast import _observed
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import _pretrained_presets as pretrained
from falak_ml.forecast import _local_distributions
from falak_ml.forecast import _statistical_distributions as statistical
from falak_ml.forecast import _validation
from falak_ml.forecast.baseline_quantiles import baseline_quantiles
from falak_ml.forecast._quantile_inputs import Calibrated, Training
from falak_ml.forecast import runner
from falak_ml.forecast import _distributions
from falak_ml.forecast import _output
from falak_ml.forecast.forest_distribution import forest_quantiles
from falak_ml.forecast.forest_distribution import forest_samples
from falak_ml.forecast.joint import sample_quantiles
from falak_ml.forecast.probabilistic import probabilistic
from falak_ml.forecast.probabilistic import quantile_regression
from falak_ml.forecast.smoothing_distribution import auto_ets_samples
from falak_ml.forecast.theta_distribution import theta_quantiles
from falak_ml.forecast.training_budget import TrainingBudget

BLEND = "quantile_ensemble"
# Shape of the boosted trees in a preset, and the most rows each model of a
# strategy learns from. A stacked model shares its rows among all leads.
_LEAVES = 8
_LEAF_ROWS = 5
_ROWS = {"direct": 20_000, "stacked": 100_000, "recursive": 20_000}
# Lags and window of a regression where the history is long enough.
_LAGS = (1, 2, 7)
_WINDOW = 7
# Fewest rows for Theta and exponential smoothing.
_LOCAL = 4
# Most leads for which the best presets train a model of each one.
_LEADS = 48


def required(models, requested):
    """Resolves overlapping blend dependencies once in training order.

    Adapted from AutoGluon 1.6.4 TimeSeriesTrainer.get_model_pred_dict.
    Each blend requires its complete candidate grid at every forecast lead.
    """
    model_set = set()
    for model_name in requested:
        model_set.update(models if model_name == BLEND else (model_name,))
    return {k: v for k, v in models.items() if k in model_set}


def ordered(rows, requested):
    """Retains the requested grids in caller order, excluding dependencies."""
    groups = rows.groupby("model", sort=False)
    return pd.concat(
        [groups.get_group(name) for name in requested], ignore_index=True
    )


def _callable(recipe):
    """Returns the underlying forecast function for lineup checks."""
    if isinstance(recipe, Training):
        recipe = recipe.recipe
    return recipe.model if isinstance(recipe, Calibrated) else recipe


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


def _trees(levels, room):
    """Combines every boosted and forest model."""
    return (
        _boosted(levels, room)
        | _forests(levels, room)
        | _boosted(levels, room, ("recursive",))
    )


_TREES = {"boosted": _boosted, "forest": _forests, "all": _trees}
_PRESETS = {
    "local": _local_distributions.lineup,
    "statistical": statistical.lineup,
    "counts": _count_distributions.lineup,
}


def _pretrained(preset, levels, options, data, room):
    """Compares pinned pretrained weights with models of the target alone."""
    period = _predictor_presets.season(options["freq"])
    method = "naive" if period == 1 else "seasonal_naive"
    season = None if period == 1 else period
    models = {
        method: baseline_quantiles(method, period=season, quantiles=levels)
    }
    combined = preset in ("pretrained_ensemble", "best")
    if combined and (room is None or room.one_step >= _LOCAL - 1):
        recent = _predictor_presets.local_rows(period)
        models["theta"] = theta_quantiles(
            period=period,
            decomposition="additive",
            max_history=recent,
            quantiles=levels,
        )
        models["ets"] = auto_ets_samples(
            period=period, max_history=recent, quantiles=levels
        )
    if combined:
        # A model per lead takes hours for the next 288 periods of five minutes.
        few = max(options["horizon"]) <= _LEADS
        models |= _boosted(levels, room, ("direct" if few else "stacked",))
    if preset != "best" or pretrained.available():
        series = data["unique_id"].nunique() if "unique_id" in data else 1
        models[pretrained.NAME] = pretrained.model(
            preset, series, quantiles=levels, covariates=bool(options["known"])
        )
    return models


def _preset(preset, levels, options, data, room):
    """Builds one of the named lineups."""
    if pretrained.leads(preset):
        return _pretrained(preset, levels, options, data, room)
    names = (*_TREES, *_PRESETS, *pretrained.PRESETS)
    if not isinstance(preset, str) or preset not in names:
        raise ValueError(f"Expected preset in {names}")
    if preset in _PRESETS:
        return _PRESETS[preset](levels)
    models = _TREES[preset](levels, room)
    if not models:
        raise ValueError(
            "The shortest history has too few rows to learn "
            f"{options['horizon'][-1]} steps ahead. Forecast fewer steps or "
            'try preset="local".'
        )
    return models


def lineup(
    models,
    levels,
    preset=None,
    *,
    point_models=None,
    calibration_windows=9,
    options=None,
    data=None,
    room=None,
):
    """Uses separate and shared lead fits by default."""
    if models is None:
        models = _preset(
            "boosted" if preset is None else preset,
            levels,
            options,
            data,
            room,
        )
    elif preset is not None:
        raise ValueError("Supply models or a preset, not both")
    if not isinstance(models, abc.Mapping):
        raise ValueError("Expected a mapping of probabilistic candidates")
    recipes = dict(models)
    windows = _validation.positive(calibration_windows, "calibration_windows")
    if point_models is not None:
        points = _output.lineup(point_models)
        if recipes.keys() & points.keys():
            raise ValueError(
                "Use distinct names for point and distribution models"
            )
        for name, candidate in points.items():
            recipes[name] = Calibrated(candidate, windows)
    _output.lineup({name: _callable(value) for name, value in recipes.items()})
    if {BLEND, "blend"}.intersection(recipes):
        raise ValueError("Reserved model name 'quantile_ensemble' or 'blend'")
    return recipes


def _native(rows, name, model, levels, options, schema, **schedule):
    """Converts complete sample paths only after checking their full grid."""
    frame = probabilistic(rows, {name: model}, **options, **schedule)
    label, values = _distributions.labels(frame)
    signature = (label, tuple(values))
    if schema.setdefault(name, signature) != signature:
        raise ValueError(f"Distribution labels changed for {name!r}")
    if label == "sample":
        rows = sample_quantiles(frame, levels)
    else:
        if not set(levels).issubset(values):
            raise ValueError(f"Missing requested quantiles for {name!r}")
        rows = frame.loc[frame["quantile"].isin(levels)]
    columns = ["quantile" if c == label else c for c in frame]
    return rows[columns]


def _past(source, name, model, levels, options, schema, windows, step):
    """Issues the validation forecasts of one native recipe."""
    parts = [
        _native(
            rows, name, model, levels, options, schema, windows=count, step=step
        )
        for rows, count in source.folds(options["horizon"][-1], windows, step)
    ]
    return source.scored(pd.concat(parts, ignore_index=True))


def _evaluate(rows, name, model, options, windows, step):
    """Issues point forecasts for past dates, or for the next one."""
    panel = _observed.prepare(
        rows,
        options["freq"],
        options["known"],
        options["past"],
        options["static"],
        options["categorical"],
        allow_unequal_starts=True,
    )
    past, live = runner.evaluate(
        panel,
        {name: model},
        horizon=options["horizon"][-1],
        windows=windows,
        step=step,
        max_history=options["max_history"],
        level=None,
        calibration_window=None,
        ensemble=False,
        select=False,
        live=not windows,
    )
    result = past if windows else live
    return result.loc[result["horizon"].isin(options["horizon"])]


def _points(source, name, recipe, levels, options, windows, step):
    """Calibrates after a warmup period, through the live forecast."""
    args = (name, recipe.model, options)
    folds = source.folds(
        options["horizon"][-1], windows, step, warmup=recipe.windows
    )
    past = pd.concat(
        [_evaluate(rows, *args, size, step) for rows, size in folds],
        ignore_index=True,
    )
    live = _evaluate(source.frame, *args, 0, step)
    origins = sorted(past["origin"].unique())
    past = source.scored(past)
    results = []
    # Each origin sees only the already released targets of earlier forecasts.
    for index in range(recipe.windows, len(origins) + 1):
        targets = (
            live
            if index == len(origins)
            else past.loc[past["origin"] == origins[index]]
        )
        if targets.empty:
            continue
        start = origins[index - recipe.windows]
        cutoff = targets["origin"].iat[0]
        pool = past.loc[
            past["origin"].between(start, cutoff, inclusive="left")
            & (past["available_at"] < cutoff)
        ]
        if pool.empty:
            raise ValueError("No calibration errors released before forecast")
        rows = calibration.calibrated_quantiles(
            pool, targets, ("horizon",), levels
        )
        columns = [
            "unique_id",
            "ds",
            "reference",
            "origin",
            "horizon",
            "train_end",
            "n_train",
            "bridge",
            "quantile",
            "prediction",
            "model",
        ]
        if "actual" in rows:
            columns.extend(["actual", "available_at"])
        results.append(rows[columns])
    future = results.pop()
    history = pd.concat(results, ignore_index=True) if results else None
    return history, future


def run(
    source,
    recipes,
    levels,
    options,
    schema,
    policy,
    *,
    failures=None,
    predict=False,
    search=None,
):
    """Evaluates whole candidates with optional failure isolation.

    Adapted from AutoGluon 1.6.4 Trainer.get_model_pred_dict. Discard failed
    models from both grids before fitting a blend or ranking any candidates.
    """
    kept, past, future = {}, [], []
    windows = 0 if predict else policy["windows"]
    step = policy["step"]
    if search is not None:
        search.start()
    for name, candidate in recipes.items():
        stage = "fit" if windows else "predict"
        history = None
        try:
            recipe, settings = candidate, options
            if isinstance(candidate, Training):
                recipe, settings = candidate.bind(source.rows, name, options)
            args = (name, recipe, levels, settings)
            if isinstance(recipe, Calibrated):
                history, live = _points(source, *args, windows, step)
                schema[name] = ("quantile", levels)
            else:
                if windows:
                    history = _past(source, *args, schema, windows, step)
                stage = "predict"
                live = _native(source.frame, *args, schema)
        except (ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
            if failures is None:
                raise
            failures[name] = errors.EstimatorFailure(stage, exc).details
            schema.pop(name, None)
            if search is not None and search.failed(
                name, len(kept), len(failures)
            ):
                break
            continue
        kept[name] = candidate
        if history is not None:
            past.append(history)
        future.append(live)
        if search is not None and search.finished(
            name, history, live, len(failures or {})
        ):
            break
    if not kept:
        if search is not None and search.skipped_models:
            raise ValueError(
                f"No candidate succeeded within the time limit: {failures}"
            )
        raise ValueError(f"All quantile candidates failed: {failures}")
    validation = pd.concat(past, ignore_index=True) if windows else None
    return validation, pd.concat(future, ignore_index=True), kept
