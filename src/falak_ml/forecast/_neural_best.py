# SPDX-License-Identifier: SUL-1.0
"""Publishes the best validation weights for inference during an offline fit."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from falak_ml import _output
from falak_ml.forecast import _neural_files as files
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _ragged

# Settings that a resumed fit may change.
_FREE = ("epochs", "patience", "min_delta", "device", "devices")


def _origin(path: Path) -> dict | None:
    """Reads what a saved model was fitted on, or None for another file."""
    try:
        with np.load(path, allow_pickle=False) as arrays:
            metadata = json.loads(arrays["metadata"].item())
        for name in _FREE:
            metadata["recipe"].pop(name, None)
    except (
        AttributeError,
        EOFError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
    ):
        return None
    return metadata


def _same(archive: Path, path: Path) -> bool:
    """Checks whether the fit that wrote an archive also wrote this file."""
    mine, other = _origin(archive), _origin(path)
    if other is not None and "fit" not in other:
        # Earlier versions did not name the fit.
        mine.pop("fit", None)
    return mine == other


@dataclasses.dataclass
class Best:
    """One writer per fit, including the frozen validation release boundary."""

    recipe: object
    schema: _ragged.Schema
    cutoff: pd.Timestamp
    path: Path
    _fit: dict = dataclasses.field(default_factory=dict)
    _written: bool = False
    _found: bool = False

    def attach(self, session) -> None:
        """Checks destinations and includes the incumbent on resumption."""
        if not self.recipe.validation_windows:
            raise ValueError("best_checkpoint requires validation_windows > 0")
        if session.path and self.path.resolve() == session.path.resolve():
            raise ValueError("best_checkpoint and checkpoint must differ")
        self._found = os.path.lexists(self.path)
        if self._found and not session.epochs:
            raise FileExistsError(
                f"The file {self.path} exists. Use a new best_checkpoint "
                "path, or resume the fit that wrote it from its checkpoint."
            )
        files.claim(self.path, "best_checkpoint")
        if session.identity is not None:
            self._fit = {"fit": session.identity.code}
        session.best_writer = self.write
        if session.best:
            self.write(session.best)

    def write(self, state: dict) -> None:
        """Makes only complete archives visible to validation observers."""
        with files.partial(self.path) as archive:
            pooled.save_weights(
                self.recipe,
                self.schema,
                self.cutoff,
                state,
                archive,
                **self._fit,
            )
            if self._found and not _same(archive, self.path):
                raise FileExistsError(
                    f"The file {self.path} doesn't come from this fit. Use a "
                    "new best_checkpoint path."
                )
            if self._written or self._found:
                os.replace(archive, self.path)
            else:
                _output.publish(archive, self.path)
        self._written, self._found = True, False


def bind(recipe, schema, cutoff, path) -> Best | None:
    """Binds an optional deployment path to the complete model schema."""
    if path is None:
        return None
    return Best(recipe, schema, cutoff, Path(path).absolute())
