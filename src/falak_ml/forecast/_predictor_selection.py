# SPDX-License-Identifier: SUL-1.0
"""Resolve evaluation requests without running unrequested candidates."""

import collections
from collections import abc
import dataclasses
import time

import pandas as pd

from falak_ml.forecast import _predictor_fit as fitting

Models = abc.Sequence[str] | str | None


def names(fit: fitting.Fit, models: Models) -> tuple[str, ...]:
    """Returns valid requested model names in caller order."""
    return resolve((*fit.members, "ensemble"), models)


def resolve(choices: tuple[str, ...], models: Models) -> tuple[str, ...]:
    """Validates a selection against the models available at this origin."""
    if models is None:
        return choices
    if isinstance(models, str):
        models = (models,)
    if not isinstance(models, abc.Sequence) or not models:
        raise ValueError("Expected a model name or nonempty sequence of names")
    if any(not isinstance(m, str) or m not in choices for m in models):
        raise ValueError(f"Expected models from {choices}")
    if len(models) != len(set(models)):
        raise ValueError("Expected distinct model names")
    return tuple(models)


def quantiles(
    choices: tuple[str, ...], winner: str, model: str | None, models: Models
) -> tuple[str, ...]:
    """Uses the validation winner when neither selection is specified."""
    if model is None:
        return resolve(choices, winner if models is None else models)
    if models is not None:
        raise ValueError("Supply either model or models")
    if not isinstance(model, str) or model not in choices:
        raise ValueError(f"Unknown quantile model {model!r}")
    return (model,)


def select(fit: fitting.Fit, requested: tuple[str, ...]) -> fitting.Fit:
    """Narrows an evaluation view before transferring or updating members."""
    needed = set(requested)
    if "ensemble" in needed:
        needed.update(fit.counts)
    members = {k: v for k, v in fit.members.items() if k in needed}
    return dataclasses.replace(fit, members=members)


def forecast(
    fit: fitting.Fit,
    future: pd.DataFrame | None,
    requested: tuple[str, ...],
    seconds: collections.Counter | None = None,
) -> pd.DataFrame:
    """Computes each required forecast once and combines frozen votes.

    Adds the elapsed time of each member to seconds, if they are wanted.
    """
    frames = {}
    for name in fit.members:
        start = time.perf_counter()
        frames[name] = fit.predict(future, name)
        if seconds is not None:
            seconds[name] += time.perf_counter() - start
    if "ensemble" in requested:
        frames["ensemble"] = fitting.combine(frames, fit.counts)
    return pd.concat([frames[name] for name in requested], ignore_index=True)
