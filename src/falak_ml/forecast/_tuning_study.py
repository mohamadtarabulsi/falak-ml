# SPDX-License-Identifier: SUL-1.0
"""Bind a stored Optuna study to one comparable validation problem."""

import dataclasses
import hashlib
import importlib
import inspect
import math
from typing import Any

import pandas as pd

from falak_ml.forecast import _trial_settings
from falak_ml.forecast._auto_search import FamilySearch

_SIGNATURE = "falak_validation_v1"
RANK = "falak_rank"


def _identity(value):
    """Include built-in preset settings and callback source where available."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__qualname__,
            tuple(
                (field.name, _identity(getattr(value, field.name)))
                for field in dataclasses.fields(value)
            ),
        )
    if not callable(value):
        return value
    module = getattr(value, "__module__", type(value).__module__)
    name = getattr(value, "__qualname__", type(value).__qualname__)
    settings = None
    if (
        module == "falak_ml.forecast.search_presets"
        and name == "search_preset.<locals>.suggest"
    ):
        options = inspect.getclosurevars(value).nonlocals
        settings = tuple(options[key] for key in ("names", "seed", "options"))
    try:
        source = inspect.getsource(value)
    except (TypeError, OSError):
        source = None
    return module, name, settings, source


def _signature(frame, context, boundary):
    """Hash validation inputs, masking even late labels before the holdout."""
    if boundary is not None:
        cutoff, overlap = boundary
        past = frame.loc[frame["ds"] < cutoff].copy()
        past.loc[past["available_at"] >= cutoff, "y"] = 0.0
        if overlap and "known_at" in frame:
            # The last validation origin requests a full path. Hash only
            # exogenous inputs on dates that overlap the holdout.
            suffix = frame.loc[frame["ds"] >= cutoff]
            crossed = suffix.groupby("unique_id", sort=False).head(overlap)
            crossed = crossed.assign(y=0.0, available_at=cutoff)
            past = pd.concat([past, crossed], ignore_index=True)
        frame = past
    metadata = (
        tuple(frame.columns),
        _trial_settings.kinds(frame),
        boundary,
        tuple(_identity(value) for value in context),
    )
    digest = hashlib.sha256(repr(metadata).encode())
    for _, series in frame.items():
        # Separate columns to avoid ambiguous joins such as ("ab", "c")
        # and ("a", "bc") when materializing text for categorical features.
        hashes = pd.util.hash_pandas_object(series, index=False)
        digest.update(hashes.to_numpy().tobytes())
    return digest.hexdigest()


def _rank(record):
    """Preserve the existing secondary loss and deterministic tie break."""
    values = record.user_attrs.get(RANK)
    if (
        not isinstance(values, list)
        or not values
        or not all(
            isinstance(number, float) and math.isfinite(number)
            for number in values
        )
        or values[0] != record.value
    ):
        raise ValueError("Invalid stored validation rank")
    return (*values, record.number)


def _storage(optuna, storage):
    """Opens a SQLite file so that no connection outlives its transaction.

    SQLAlchemy would keep one open after the search. Windows then refuses to
    move or delete the file, and Python 3.13 and later warn about it.
    """
    if not isinstance(storage, str):
        return storage
    sqlalchemy = importlib.import_module("sqlalchemy")
    url = sqlalchemy.engine.make_url(storage)
    if url.get_backend_name() != "sqlite" or ":memory:" in (
        url.database or ":memory:"
    ):
        return storage
    return optuna.storages.RDBStorage(
        storage, engine_kwargs={"poolclass": sqlalchemy.pool.NullPool}
    )


@dataclasses.dataclass(frozen=True)
class Persistence:
    """Options shared by all the independent family studies."""

    storage: Any
    name: str
    resume: bool
    fingerprint: str

    def open(self, optuna, family):
        """Open a compatible study and recover one incumbent for rescoring."""
        name = self.name if family is None else f"{self.name}::{family}"
        signature = f"{family}:{self.fingerprint}"
        storage = _storage(optuna, self.storage)
        try:
            study = optuna.create_study(
                storage=storage,
                study_name=name,
                direction="minimize",
            )
        except optuna.exceptions.DuplicatedStudyError:
            if not self.resume:
                raise
            study = optuna.load_study(storage=storage, study_name=name)
        else:
            study.set_user_attr(_SIGNATURE, signature)
        observed = study.user_attrs.get(_SIGNATURE)
        records = study.get_trials(deepcopy=False)
        if study.directions != [optuna.study.StudyDirection.MINIMIZE]:
            raise ValueError("Expected a single minimizing study")
        if observed != signature:
            raise ValueError(
                "Stored study is incompatible with this validation problem"
            )
        state = optuna.trial.TrialState
        if any(trial.state == state.WAITING for trial in records):
            raise ValueError("Resolve queued trials before resuming a study")
        valid = (item for item in records if item.state == state.COMPLETE)
        incumbent = min(valid, key=_rank, default=None)
        return study, len(records), incumbent


def build(
    storage,
    name,
    resume,
    suggest,
    frame,
    *context,
    boundary=None,
    signature_fn=_signature,
):
    """Opt in to durable studies only when both name and storage are set."""
    if not isinstance(resume, bool):
        raise ValueError("resume must be boolean")
    if storage is None and name is None and not resume:
        return None
    if (
        storage is None
        or (isinstance(storage, str) and not storage.strip())
        or not isinstance(name, str)
        or not name.strip()
    ):
        raise ValueError("Provide both storage and a nonempty study_name")
    if suggest is None or (
        isinstance(suggest, FamilySearch) and suggest.sampler == "random"
    ):
        raise ValueError("storage requires an Optuna-backed suggest")
    fingerprint = signature_fn(frame, (suggest, *context), boundary)
    return Persistence(storage, name, resume, fingerprint)


def confirm(record, trial, row, keys):
    """Reject changed parameter usage or a nonreproducible incumbent."""
    scores = [float(row[key].item()) for key in keys]
    previous = record.user_attrs[RANK]
    if (
        trial.params != record.params
        or len(scores) != len(previous)
        or not all(
            math.isclose(value, old, rel_tol=1e-9, abs_tol=1e-12)
            for value, old in zip(scores, previous)
        )
    ):
        raise ValueError("Stored trial did not reproduce. Use a new study_name")
