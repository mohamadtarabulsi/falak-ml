# SPDX-License-Identifier: SUL-1.0
"""Static and adaptive candidate schedules for native Polars validation."""

from collections import abc
import functools
import hashlib
import importlib
import inspect

from falak_ml.forecast import _candidate_errors as errors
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
    "short",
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


def _attempt(evaluator, failures):
    """Lets an evaluator record a failed candidate and return None for it."""
    if failures is None:
        return evaluator

    def run(data, lineup, **options):
        [name] = lineup
        try:
            validate = functools.partial(evaluator, data, **options)
            return errors.capture(validate, lineup)
        except errors.EstimatorFailure as error:
            failures[name] = error.details
        # Its own lags or options can fail as well as its estimator.
        except Exception as error:  # pylint: disable=broad-exception-caught
            failures[name] = errors.EstimatorFailure("forecast", error).details
        return None

    return run


def _score(observe, name, forecast):
    """Scores a candidate, or returns None after its failure."""
    return None if forecast is None else observe(name, forecast)


def _rank(row, keys):
    """Returns what a sampler minimizes, or None after a failure."""
    return None if row is None else [float(row[key].item()) for key in keys]


def _stopped(budget, row, failures, index, total):
    """Charges a failed candidate for its time, but not toward patience."""
    skipped = len(failures or {})
    if row is None:
        return budget.failed(index + 1 - skipped, skipped, total)
    return budget.finished(row, total, skipped=skipped)


def failure_table(failures=None):
    """Lists the skipped candidates like tune(), as a Polars table."""
    engine = _library("polars")
    table = errors.report(failures)
    schema = dict.fromkeys(table.columns, engine.String)
    return engine.DataFrame(table.to_dict("list"), schema=schema)


def ranking(board, keys, failures):
    """Sorts the scores of the candidates that finished every window."""
    if not board:
        raise ValueError(f"No model completed validation. Failures {failures}")
    return _library("polars").concat(board).sort(keys, maintain_order=True)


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
    failures,
):
    """Evaluate fixed models or alternate trials from independent studies."""
    trials = _validation.positive(trials, "trials")
    _tuning_trials.validate_seed(seed)
    _tuning_trials.validate(suggest, sampler_factory, on_trial)
    if suggest is None:
        if trials != 10 or seed != 0:
            raise ValueError("trials and seed require suggest")
        _tuning_study.build(storage, study_name, resume, None, frame)
        budget.start()
        alone = budget.limited or failures is not None
        forecasts = _predictions(
            frame,
            lineup,
            settings,
            _attempt(evaluator, failures),
            combine=not alone,
            **cv,
        )
        for index, (name, forecast) in enumerate(forecasts):
            row = _score(observe, name, forecast)
            if _stopped(budget, row, failures, index, len(lineup)):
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
            # An earlier winner must finish again before the search goes on.
            evaluate = _attempt(evaluator, failures if replay is None else None)
            forecast = evaluate(
                frame, candidate, include_reference=True, **cv, **plan
            )
            row = _score(observe, name, forecast)
        except BaseException:
            if replay is None:
                _tuning_trials.finish(
                    studies[slot], trial, None, on_trial, name, family
                )
            raise
        if replay is not None:
            _tuning_study.confirm(replay, trial, row, keys)
        else:
            rank = _rank(row, keys)
            _tuning_trials.finish(
                studies[slot], trial, rank, on_trial, name, family
            )
        if row is not None:
            lineup.update(candidate)
            settings[name] = plan
            parameters[name] = trial.params.copy()
        if _stopped(budget, row, failures, index, trials):
            break
    return parameters
