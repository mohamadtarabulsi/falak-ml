# SPDX-License-Identifier: SUL-1.0
"""Publishes the best validation weights for inference during an offline fit."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
import tempfile

import pandas as pd

from falak_ml import _output
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _ragged


@dataclasses.dataclass
class Best:
    """One writer per fit, including the frozen validation release boundary."""

    recipe: object
    schema: _ragged.Schema
    cutoff: pd.Timestamp
    path: Path
    _written: bool = False

    def attach(self, session) -> None:
        """Checks destinations and includes the incumbent on resumption."""
        if not self.recipe.validation_windows:
            raise ValueError("best_checkpoint requires validation_windows > 0")
        if session.path and self.path.resolve() == session.path.resolve():
            raise ValueError("best_checkpoint and checkpoint must differ")
        if os.path.lexists(self.path):
            raise FileExistsError("Use a new best_checkpoint path")
        if not self.path.parent.is_dir():
            raise FileNotFoundError(self.path.parent)
        session.best_writer = self.write
        if session.best:
            self.write(session.best)

    def write(self, state: dict) -> None:
        """Makes only complete archives visible to validation observers."""
        with tempfile.TemporaryDirectory(dir=self.path.parent) as folder:
            archive = Path(folder) / "model.npz"
            pooled.save_weights(
                self.recipe, self.schema, self.cutoff, state, archive
            )
            if self._written:
                os.replace(archive, self.path)
            else:
                _output.publish(archive, self.path)
                self._written = True


def bind(recipe, schema, cutoff, path) -> Best | None:
    """Binds an optional deployment path to the complete model schema."""
    if path is None:
        return None
    return Best(recipe, schema, cutoff, Path(path).absolute())
