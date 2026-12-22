# SPDX-License-Identifier: SUL-1.0
"""Independent optional Optuna studies with a shared completion hook."""

import importlib

import numpy as np

from falak_ml.forecast import _tuning_study
from falak_ml.forecast._auto_search import FamilySearch


def validate_seed(seed):
    """Require a seed accepted by all supported samplers."""
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("seed must be an unsigned 32-bit integer")


def validate(suggest, sampler_factory, on_trial):
    """Reject unsupported hooks before fitting even the first candidate."""
    for key, value in (
        ("sampler_factory", sampler_factory),
        ("on_trial", on_trial),
    ):
        if value is None:
            continue
        if not callable(value):
            raise ValueError(f"{key} must be callable")
        if suggest is None or (
            isinstance(suggest, FamilySearch) and suggest.sampler == "random"
        ):
            raise ValueError(f"{key} requires an Optuna-backed suggest")


def create(optuna, families, trials, seed, sampler_factory, persistence):
    """Create an independent sampler for each candidate family."""
    studies = []
    incumbents = {}
    for index, family in enumerate(families):
        offset = 0
        if persistence is not None:
            study, count, incumbent = persistence.open(optuna, family)
            offset = count * len(families)
            if incumbent is not None:
                incumbents[index] = incumbent
        family_seed = (seed + index + offset) % (2**32)
        if sampler_factory is None:
            sampler = optuna.samplers.TPESampler(
                seed=family_seed,
                n_startup_trials=min(5, max(1, trials // (2 * len(families)))),
            )
        else:
            sampler = sampler_factory(family, family_seed)
            if not isinstance(sampler, optuna.samplers.BaseSampler):
                raise ValueError(
                    "sampler_factory must return an Optuna sampler"
                )
            if any(sampler is study.sampler for study in studies):
                raise ValueError(
                    "sampler_factory must return a fresh sampler per family"
                )
        if persistence is None:
            study = optuna.create_study(direction="minimize", sampler=sampler)
        else:
            study.sampler = sampler
        studies.append(study)
    return studies, incumbents


def ask(optuna, studies, incumbents, slot, family):
    """Re-evaluate a previous winner before requesting any new draws."""
    record = incumbents.pop(slot, None)
    if record is not None:
        fixed = optuna.trial.FixedTrial(record.params, number=record.number)
        return fixed, record
    study = studies[slot]
    if family is not None:
        # Record the fixed family in trial.params for replay.
        study.enqueue_trial({"model": family})
    return study.ask(), None


def finish(study, trial, rank, on_trial, name, family):
    """Tell the sampler first, then share the completed trial with the user."""
    if rank is None:
        optuna = importlib.import_module("optuna")
        record = study.tell(trial, state=optuna.trial.TrialState.FAIL)
    else:
        trial.set_user_attr(_tuning_study.RANK, rank)
        record = study.tell(trial, rank[0])
    if on_trial is not None:
        on_trial(name, family, record)
