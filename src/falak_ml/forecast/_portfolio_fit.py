# SPDX-License-Identifier: SUL-1.0
"""Promote ranked family variants and finish each before admitting it."""

import copy

import pandas as pd

from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_stages as layers
from falak_ml.forecast import _preferred


def promotions(ranking, families, variants):
    """Offers every family one slot before any family gets its next slot."""
    trials = ranking.groupby("family", sort=False)["model"].agg(list)
    reserved = set(families)
    promoted = {}
    for rank in range(min(variants, max(map(len, trials)))):
        for family in families:
            if rank >= len(trials[family]):
                continue
            name = family
            if rank:
                name = f"{family}_{rank + 1}"
                while name in reserved:
                    name += "_"
                reserved.add(name)
            promoted[name] = trials[family][rank]
    return promoted


def _with_blend(rows, counts):
    blend = fitting.combine(layers.frames(rows), counts)
    return pd.concat([rows, blend], ignore_index=True)


def _votes(rows, size, objective, preset):
    """Fits the blend, keeping the leading model of a preset if in doubt."""
    counts = layers.select(rows, size, objective, None)[1]
    favorite = _preferred.settle(None, set(rows["model"]), preset)
    blending = _preferred.Blending(
        layers.select, fitting.combine, objective, size
    )
    return _preferred.votes(rows, counts, favorite, blending)


def deploy(
    config,
    history,
    blend,
    models,
    promoted,
    windows,
    calibration_windows,
    validation_refit,
    ensemble_size,
    preset,
    on_error,
    time_limit,
    budget,
):
    """Fits members independently, then votes using only selection forecasts.

    Holding validation, calibration and refit together lets a soft deadline
    leave a usable predictor. If any fit fails, none of that recipe's rows
    enter the blend or the archived evidence.
    """
    failures = errors.policy(on_error)
    timings = {}
    validation = []
    calibration = []
    recipes = {}
    members = {}

    def prepare(lineup):
        rows = fitting._backtests(  # pylint: disable=protected-access
            config,
            blend,
            windows,
            None,
            lineup,
            timings=timings,
            refit=validation_refit,
        )
        held = None
        if calibration_windows:
            held = fitting._backtests(  # pylint: disable=protected-access
                config,
                history,
                calibration_windows,
                None,
                lineup,
                timings=timings,
                stage="calibration_seconds",
            )
        return rows, held, config.refit(history, lineup, timings=timings)

    stopped = None
    for name, trial in promoted.items():
        if (
            (members or failures)
            and time_limit is not None
            and budget.elapsed >= time_limit
        ):
            stopped = "time_limit"
            break
        lineup = plan.lineup(config, {name: copy.deepcopy(models[trial])})
        if failures is None:
            rows, held, fitted = prepare(lineup)
        else:
            try:
                rows, held, fitted = errors.capture(prepare, lineup)
            except errors.EstimatorFailure as error:
                failures[name] = error.details
                timings.pop(name, None)
                continue
        validation.append(rows)
        if held is not None:
            calibration.append(held)
        recipes.update(lineup)
        members.update(fitted)
    if not members:
        raise ValueError(
            f"No portfolio member completed fitting. Failures {failures}"
        )

    rows = pd.concat(validation, ignore_index=True)
    counts, choice = _votes(rows, ensemble_size, config.objective, preset)
    evidence = _with_blend(rows, counts)
    held = None
    if calibration:
        held = _with_blend(pd.concat(calibration, ignore_index=True), counts)
    report = None
    if time_limit is not None:
        report = _budget.SearchReport(
            len(promoted), len(members), budget.elapsed, stopped
        )
    return fitting.Fit(
        history,
        recipes,
        members,
        evidence,
        counts,
        report,
        held,
        timings=timings,
        failures=failures,
        choice=choice,
    )
