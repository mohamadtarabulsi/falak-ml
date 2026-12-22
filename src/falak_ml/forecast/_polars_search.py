# SPDX-License-Identifier: SUL-1.0
"""Static and adaptive candidate schedules for native Polars validation."""

from collections import abc
import hashlib
import importlib
import inspect

import numpy as np

from falak_ml.forecast import (
    _tuning_trials,
    _tuning_study,
    _validation,
    polars_options,
    polars_input,
)
from falak_ml.forecast._tuning_study import _identity
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_fit import fit_polars

_SHARED = {
    "data",
    "models",
    "horizon",
    "freq",
    "past",
    "known",
    "static",
    "groupby",
    "sample_weight",
    "fit_kwargs",
    "keep_last_n",
    "fitted",
}


def plans(lineup, configurations, shared):
    """Validate shared data roles and resolve complete per-candidate options."""
    allowed = set(inspect.signature(fit_polars).parameters)
    if unknown := set(shared) - (allowed - {"data", "models", "horizon"}):
        raise ValueError(f"Unexpected fit options {sorted(unknown)}")
    if configurations is None:
        configurations = {}
    if not isinstance(configurations, abc.Mapping) or (
        set(configurations) - set(lineup)
    ):
        raise ValueError("configurations must map candidate names to options")
    fit_kwargs = polars_options.fit_options(
        lineup, shared.pop("fit_kwargs", None)
    )
    result = {}
    for name in lineup:
        settings = configurations.get(name, {})
        if not isinstance(settings, abc.Mapping) or (
            set(settings) - (allowed - _SHARED)
        ):
            raise ValueError(f"Invalid feature or target options for {name}")
        plan = {**shared, **settings}
        if name in fit_kwargs:
            plan["fit_kwargs"] = {name: fit_kwargs[name]}
        result[name] = plan
    return result


def _predictions(data, lineup, settings, evaluator, *, combine, **options):
    """Reuse fold designs while preserving leaderboards in candidate order."""
    groups = {}
    for name, plan in settings.items():
        # Compare by identity because arbitrary options may be arrays or
        # custom transforms without scalar equality.
        key = (
            frozenset(
                (field, id(value))
                for field, value in plan.items()
                if field != "fit_kwargs"
            )
            if combine
            else name
        )
        groups.setdefault(key, []).append(name)
    batches = {names[0]: names for names in groups.values()}
    engine = _library("polars")
    pending = {}
    for name in lineup:
        if name in batches:
            names = batches[name]
            batch = settings[name].copy()
            fit_kwargs = {
                model: kwargs
                for member in names
                for model, kwargs in settings[member]
                .get("fit_kwargs", {})
                .items()
            }
            if fit_kwargs:
                batch["fit_kwargs"] = fit_kwargs
            frame = evaluator(
                data,
                {member: lineup[member] for member in names},
                include_reference=True,
                **options,
                **batch,
            )
            if len(names) == 1:
                pending[name] = frame
            else:
                for member in names:
                    pending[member] = frame.filter(
                        engine.col("model") == member
                    )
        yield name, pending.pop(name)


def _signature(frame, context, boundary):
    """Bind one study to native validation data without unpublished labels."""
    panel = polars_input.align(frame, *boundary)
    engine = _library("polars")
    past = panel.frame.filter(engine.col("step") < panel.count).with_columns(
        y=engine.when(engine.col("release") <= panel.count).then(
            engine.col("y")
        )
    )
    metadata = (
        "polars",
        engine.__version__,
        boundary,
        past.schema,
        tuple(_identity(v) for v in context),
    )
    digest = hashlib.sha256(repr(metadata).encode())
    for column in past:
        digest.update(column.hash().to_numpy().tobytes())
    return digest.hexdigest()


def _callbacks(suggest, trials):
    """Keep family order stable across sampler dispatch and replay."""
    if callable(suggest):
        return {None: suggest}
    if (
        not isinstance(suggest, abc.Mapping)
        or not suggest
        or not all(
            isinstance(name, str) and name.strip() and callable(callback)
            for name, callback in suggest.items()
        )
    ):
        raise ValueError(
            "suggest must be callable or map family names to callables"
        )
    if trials < len(suggest):
        raise ValueError("Provide at least one trial per family")
    return dict(suggest)


def _candidate(name, callback, trial, options):
    """Resolve a fresh untrained estimator and candidate-specific settings."""
    result = callback(trial)
    estimator, extra = result if isinstance(result, tuple) else (result, {})
    candidate = polars_options.resolve_models({name: estimator})
    plan = plans(candidate, {name: extra}, options.copy())[name]
    return candidate, plan


def search(
    frame,
    lineup,
    settings,
    options,
    cv,
    observe,
    evaluator,
    budget,
    keys,
    suggest,
    trials,
    seed,
    sampler_factory,
    on_trial,
    storage,
    study_name,
    resume,
    objective,
    loss,
    horizon,
):
    """Evaluate fixed models or alternate trials from independent studies."""
    trials = _validation.positive(trials, "trials")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or not 0 <= seed < 2**32
    ):
        raise ValueError("seed must be an unsigned 32-bit integer")
    _tuning_trials.validate(suggest, sampler_factory, on_trial)
    if suggest is None:
        if trials != 10 or seed != 0:
            raise ValueError("trials and seed require suggest")
        _tuning_study.build(storage, study_name, resume, None, frame)
        budget.start()
        for name, forecast in _predictions(
            frame, lineup, settings, evaluator, combine=not budget.limited, **cv
        ):
            if budget.finished(observe(name, forecast), len(lineup)):
                break
        return {}
    callbacks = _callbacks(suggest, trials)
    families = tuple(callbacks)
    persistence = _tuning_study.build(
        storage,
        study_name,
        resume,
        callbacks[families[0]],
        frame,
        families,
        *callbacks.values(),
        int(seed),
        cv,
        options,
        objective,
        loss,
        boundary=(options.get("freq", "D"), horizon),
        signature_fn=_signature,
    )
    try:
        optuna = importlib.import_module("optuna")
    except ImportError as exc:
        raise ImportError(
            "Install falak-ml[platform] for adaptive search"
        ) from exc
    studies, incumbents = _tuning_trials.create(
        optuna, families, trials, int(seed), sampler_factory, persistence
    )
    budget.start()
    parameters = {}
    for index in range(trials):
        name = f"trial-{index+1}"
        slot = index % len(families)
        family = families[slot]
        trial, replay = _tuning_trials.ask(
            optuna, studies, incumbents, slot, None
        )
        try:
            candidate, plan = _candidate(
                name, callbacks[family], trial, options
            )
            row = observe(
                name,
                evaluator(
                    frame, candidate, include_reference=True, **cv, **plan
                ),
            )
        except BaseException:
            if replay is None:
                _tuning_trials.finish(
                    studies[slot], trial, None, on_trial, name, family
                )
            raise
        if replay is not None:
            _tuning_study.confirm(replay, trial, row, keys)
        else:
            _tuning_trials.finish(
                studies[slot],
                trial,
                [float(row[key].item()) for key in keys],
                on_trial,
                name,
                family,
            )
        lineup.update(candidate)
        settings[name] = plan
        parameters[name] = trial.params.copy()
        if budget.finished(row, trials):
            break
    return parameters
