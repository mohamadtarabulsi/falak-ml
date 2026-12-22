# SPDX-License-Identifier: SUL-1.0
"""Reusable datasets for training and evaluating Falak neural networks."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd

from falak_ml.forecast import _neural_best
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _neural_validation
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast import neural_training

if TYPE_CHECKING:
    from falak_ml.forecast._neural_batches import WindowBatches

_KEYS = ["unique_id", "ds"]
_WINDOW_SETTINGS = (
    "static_embeddings",
    "context",
    "block_size",
    "output_chunk_shift",
    "calendar",
    "validation_windows",
    "stride",
    "max_samples_per_ts",
)


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class NeuralTrainingDataset:
    """Map-style training windows built by a neural recipe's training_dataset.

    The index and individual tensor samples are copies. The training loop
    reads overlapping views and gathers just one minibatch at a time.
    """

    _recipe: windows.Recipe
    _grid: pooled.Grid
    _frame: pd.DataFrame
    _signature: str
    _schema: _ragged.Schema
    _cutoff: pd.Timestamp
    _batches: WindowBatches

    @classmethod
    def prepare(
        cls,
        recipe: windows.Recipe,
        data: DataSource,
        freq: str,
        known: abc.Sequence[str],
        past: abc.Sequence[str],
        static: abc.Sequence[str],
        categorical: abc.Sequence[str],
        sample_weight: str | None,
        *,
        validation_data: DataSource | None = None,
        validation_weight: str | None = None,
    ) -> NeuralTrainingDataset:
        """Builds an origin-safe dataset while keeping validation separate."""
        args = (
            data,
            freq,
            known,
            static,
            categorical,
            past,
            recipe,
            sample_weight,
        )
        if validation_data is not None:
            prepared = _neural_validation.training(
                *args, validation_data, validation_weight
            )
        elif validation_weight is not None:
            raise ValueError("validation_weight requires validation_data")
        else:
            prepared = pooled.training(*args)
        grid, frame, signature, schema, cutoff = prepared
        batches = windows.backend().WindowBatches.build(recipe, grid, frame)
        dataset = cls(recipe, grid, frame, signature, schema, cutoff, batches)

        # Require a released target prefix for each simulated issue date.
        grouped = frame.groupby("unique_id", sort=False)
        latest = grouped["available_at"].cummax().to_numpy()
        rows = dataset._rows()
        issued = rows - recipe.output_chunk_shift
        dates = frame["ds"].to_numpy()[issued]
        keep = latest[issued - 1] < dates
        if schema.known:
            released = grouped["known_at"].cummax().to_numpy()
            keep &= released[rows + recipe.block_size - 1] < dates
        if not keep.any():
            raise ValueError("No training windows with inputs released in time")
        return dataset if keep.all() else dataset.select(np.flatnonzero(keep))

    def __len__(self) -> int:
        return len(self._batches.valid)

    def __getitem__(self, position: int) -> dict[str, Any]:
        if not isinstance(position, (int, np.integer)) or isinstance(
            position, (bool, np.timedelta64)
        ):
            raise TypeError("Window index must be an integer")
        if not -len(self) <= int(position) < len(self):
            raise IndexError("Window index out of range")
        return self._batches.example(
            int(position),
            self._recipe.context,
            self._grid.layout,
            self._recipe.output_chunk_shift,
        )

    def _rows(self) -> np.ndarray:
        """Maps padded window starts to first target rows in the source."""
        series, start = np.divmod(
            self._batches.valid.numpy(), self._batches.targets.shape[1]
        )
        offsets = self._grid.lengths.cumsum() - self._grid.targets.shape[1]
        return (
            offsets[series]
            + start
            + self._recipe.context
            + self._recipe.output_chunk_shift
        )

    @property
    def index(self) -> pd.DataFrame:
        """Returns one key per sample. The date is its first target date."""
        return self._frame[_KEYS].iloc[self._rows()].reset_index(drop=True)

    def select(self, positions: abc.Iterable[int]) -> NeuralTrainingDataset:
        """Keeps distinct windows in series and date order."""
        try:
            values = tuple(positions)
        except TypeError as exc:
            raise ValueError("Provide an iterable of window positions") from exc
        if (
            not values
            or any(
                not isinstance(i, (int, np.integer))
                or isinstance(i, (bool, np.timedelta64))
                or not 0 <= i < len(self)
                for i in values
            )
            or len(set(values)) != len(values)
        ):
            raise ValueError("Select distinct valid window positions")
        if len(values) == len(self):
            return self
        selected = self._batches.subset(
            self._recipe, self._grid, np.asarray(values, dtype=int)
        )
        return dataclasses.replace(self, _batches=selected)

    def check_recipe(self, recipe: windows.Recipe) -> None:
        """Rejects changes to the window layout and validation split."""
        for key in _WINDOW_SETTINGS:
            if getattr(recipe, key) != getattr(self._recipe, key):
                raise ValueError(
                    f"Incompatible training dataset setting: {key}"
                )

    def _train(self, recipe, **options):
        self.check_recipe(recipe)
        signature = self._signature
        if self._batches.selection:
            signature += ":windows=" + self._batches.selection
        return windows.backend().train(
            recipe,
            self._grid,
            self._frame,
            signature,
            prepared=self._batches,
            **options,
        )

    @neural_training.collective
    def fit(self, recipe, **options: Any):
        """Trains a compatible model, retaining the complete source cutoff."""
        best = _neural_best.bind(
            recipe,
            self._schema,
            self._cutoff,
            options.pop("best_checkpoint", None),
        )
        network, training = self._train(recipe, best=best, **options)
        return self._schema, self._cutoff, network, training

    def probe(self, recipe, trial) -> None:
        """Runs a training diagnostic on the same windows without a holdout."""
        self._train(recipe, probe=trial)


def probe_data(recipe, data, freq, known, past, static, categorical, weight):
    """Prepares training windows once or checks a preselected dataset."""
    if isinstance(data, NeuralTrainingDataset):
        if (
            freq is not None
            or weight is not None
            or any(len(role) for role in (known, past, static, categorical))
        ):
            raise ValueError(
                "Set frequency and roles when preparing the dataset"
            )
        data.check_recipe(recipe)
        return data
    return recipe.training_dataset(
        data,
        freq="D" if freq is None else freq,
        known=known,
        past=past,
        static=static,
        categorical=categorical,
        sample_weight=weight,
    )


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class NeuralPredictionDataset:
    """Prepared inference inputs grouped by the length of the forecast gap."""

    _schema: _ragged.Schema
    _context: int
    _calendar: bool
    _shift: int
    _groups: tuple[features.Panel, ...]
    _origin: pd.Timestamp

    @classmethod
    def prepare(
        cls, fitted, history, horizon, future
    ) -> NeuralPredictionDataset:
        """Validates the history, all intervening dates and future inputs."""
        groups, origins = zip(
            *pooled.prediction(fitted, history, horizon, future), strict=True
        )
        return cls(
            fitted.fields,
            fitted.recipe.context,
            fitted.recipe.calendar,
            fitted.recipe.output_chunk_shift,
            groups,
            origins[0],
        )

    def __len__(self) -> int:
        return sum(len(group.targets) for group in self._groups)

    @property
    def index(self) -> pd.DataFrame:
        """Returns requested keys, omitting intermediate forecast dates."""
        frames = [group.keys for group in self._groups]
        return self._collect(frames)

    def _collect(self, frames) -> pd.DataFrame:
        frame = pd.concat(frames, ignore_index=True)
        return frame[frame["ds"] >= self._origin].sort_values(
            _KEYS, ignore_index=True
        )

    def _batches(self, size: int):
        """Slices aligned context and future matrices without copying them."""
        for grid in self._groups:
            for start in range(0, len(grid.targets), size):
                end = start + size
                keys = grid.keys.iloc[start * grid.horizon : end * grid.horizon]
                yield features.Panel(
                    grid.targets[start:end],
                    grid.known[start:end],
                    keys.reset_index(drop=True),
                    grid.horizon,
                )

    def predict(
        self, fitted, inference, batch_size: int | None
    ) -> pd.DataFrame:
        """Checks the new model's release boundary before each inference run."""
        if (
            fitted.fields != self._schema
            or fitted.recipe.context != self._context
            or fitted.recipe.calendar != self._calendar
            or fitted.recipe.output_chunk_shift != self._shift
        ):
            raise ValueError("Incompatible neural prediction dataset")
        if fitted.cutoff >= self._origin:
            raise ValueError("Prediction must follow the training cutoff")
        size = (
            fitted.recipe.batch_size
            if batch_size is None
            else _validation.positive(batch_size, "batch_size")
        )
        return self._collect([inference(grid) for grid in self._batches(size)])
