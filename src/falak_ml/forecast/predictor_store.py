# SPDX-License-Identifier: SUL-1.0
"""Read-only, on-demand access to a saved predictor's fitted candidates."""

from collections import abc
import contextlib
import dataclasses
import os
import types
from typing import Self

import pandas as pd

from falak_ml.forecast import _integer_steps
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_io as archive
from falak_ml.forecast import _predictor_reports
from falak_ml.forecast import _predictor_summary as summary
from falak_ml.forecast import _predictor_transfer as transfer
from falak_ml.forecast import _short_series
from falak_ml.forecast import objects
from falak_ml.forecast.checkpoints import Checkpoint
from falak_ml.forecast.panel import _calendar

_Selection = str | abc.Sequence[str] | None


class _Candidates:
    """Loads a candidate and its recipe as one checked pair on demand."""

    def __init__(self, bundle, checkpoints):
        self.bundle = bundle
        self.checkpoints = checkpoints
        data, self.config, history, self.origin = archive.read_manifest(bundle)
        self.backup = archive.backup(bundle, data, self.config, checkpoints)
        self.labels = data["labels"]
        self.entries = {
            name: (index, info)
            for index, (name, info) in enumerate(data["recipes"])
        }
        # The calibration checks require candidate names and their shared
        # origin. Each member must match that origin when it is decoded.
        names = dict.fromkeys(
            self.entries, types.SimpleNamespace(origin=self.origin)
        )
        self.evidence = archive.assemble(data, self.config, history, names, {})
        if self.evidence.calibration is not None:
            calibration.check(self.evidence, self.config.horizon)
        self.cache = {}
        self.reserved = None

    def fetch(self, name):
        """Checks transfer IDs even for sequential, uncached reads."""
        if name in self.cache:
            return self.cache[name]
        index, info = self.entries[name]
        with archive.checked():
            member, recipe = archive.read_candidate(
                self.bundle,
                index,
                info,
                self.evidence.history,
                self.config,
                self.checkpoints,
                self.origin,
            )
            # pylint: disable-next=protected-access
            reserved = member._reserved
            if self.reserved is None:
                state = dataclasses.replace(
                    self.evidence, members={name: member}
                )
                transfer.check(state, self.config.freq, self.config.horizon)
                self.reserved = reserved
            elif self.reserved != reserved:
                raise ValueError("Inconsistent transfer history across members")
            return member, recipe


class _View(abc.Mapping):
    """Projects the candidate pairs to a mapping of members or recipes."""

    def __init__(self, candidates, index):
        self._candidates = candidates
        self._index = index

    def __len__(self):
        return len(self._candidates.entries)

    def __iter__(self):
        return iter(self._candidates.entries)

    def __contains__(self, key):
        return key in self._candidates.entries

    def __getitem__(self, key):
        return self._candidates.fetch(key)[self._index]


@_integer_steps.supported
class PredictorStore(_predictor_reports.Reports):
    """Reads a saved Predictor without loading all its estimators.

    Use as a context manager or call close() to release the open file.
    History, validation and calibration evidence stay in memory while open.
    Model payloads are checked at first use. Call persist(None) to load
    and check every member before serving forecasts.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        checkpoints: abc.Collection[Checkpoint] = (),
    ):
        """Opens an existing archive with optional local checkpoints."""
        if objects.stored(path):
            raise ValueError(
                f"{os.path.basename(path)} stores Python objects. "
                "PredictorStore only opens files with numbers and settings. "
                "If you trust whoever wrote this one, use "
                "Predictor.load(path, trusted=True)"
            )
        with contextlib.ExitStack() as stack, archive.checked():
            bundle = stack.enter_context(archive.open_bundle(path))
            candidates = _Candidates(bundle, tuple(checkpoints))
            self._candidates = candidates
            self._config = candidates.config
            self._fit = dataclasses.replace(
                candidates.evidence,
                members=_View(candidates, 0),
                recipes=_View(candidates, 1),
                backup=candidates.backup,
            )
            self._stack = stack.pop_all()

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(
        self, exc_type: object, exc_value: object, traceback: object
    ) -> None:
        self.close()

    def close(self) -> None:
        """Closes this store, releasing cached members and metadata."""
        self._stack.close()
        self._fit = None
        self._candidates = None

    def _ensure_open(self):
        if self._fit is None:
            raise ValueError("Predictor store is closed")

    @property
    def _state(self) -> fitting.Fit:
        self._ensure_open()
        return self._fit

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the next forecast date without loading a candidate."""
        self._ensure_open()
        return self._candidates.origin

    def fit_summary(self) -> pd.DataFrame:
        """Returns stored scores and timings without loading any estimator."""
        return summary.describe(
            self._state,
            self.leaderboard(),
            self.weights,
            labels=self._candidates.labels,
        )

    def make_future_dataframe(self) -> pd.DataFrame:
        """Returns the expected ID and date grid without loading a model."""
        history = _short_series.panel(self._state)
        ids = history["unique_id"].unique()
        dates = _calendar(self.origin, self._config.horizon, self._config.freq)
        return pd.MultiIndex.from_product(
            (ids, dates), names=["unique_id", "ds"]
        ).to_frame(index=False)

    @property
    def persisted_models(self) -> tuple[str, ...]:
        """Lists cached candidates in search order."""
        return tuple(
            name
            for name in self._state.members
            if name in self._candidates.cache
        )

    def _names(self, models):
        fit = self._state
        if models is None:
            return tuple(fit.members)
        if isinstance(models, str):
            models = (models,)
        if not isinstance(models, abc.Sequence) or not models:
            raise ValueError("Expected a model name or nonempty sequence")
        selected = set()
        for name in models:
            if not isinstance(name, str):
                raise ValueError("Model names must be strings")
            if name == "ensemble":
                selected.update(fit.counts)
            elif name in fit.members:
                selected.add(name)
            else:
                raise ValueError(f"Unknown model: {name!r}")
        return tuple(name for name in fit.members if name in selected)

    def persist(self, models: _Selection = "ensemble") -> tuple[str, ...]:
        """Caches the voting members, named candidates or all with None.

        Returns the newly cached names. If any requested candidate fails
        to load, the previous cache remains intact.
        """
        names = self._names(models)
        cache = self._candidates.cache
        loaded = {
            name: self._candidates.fetch(name)
            for name in names
            if name not in cache
        }
        cache.update(loaded)
        return tuple(loaded)

    def unpersist(self, models: _Selection = None) -> tuple[str, ...]:
        """Drops selected candidates from memory and returns removed names."""
        names = self._names(models)
        cache = self._candidates.cache
        removed = tuple(name for name in names if name in cache)
        for name in removed:
            del cache[name]
        return removed
