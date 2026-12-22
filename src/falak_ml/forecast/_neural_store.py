# SPDX-License-Identifier: SUL-1.0
"""Validate external neural windows and load tensors inside each minibatch."""

from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from falak_ml.forecast import _neural_categories, _neural_panel
from falak_ml.forecast import _neural_windows, _ragged, _sample_weights

# Access the normalized rows and tensor views of one internal dataset at a time.
# pylint: disable=protected-access


@dataclasses.dataclass
class _Checks:
    """Cross-window consistency checks discarded after the initial pass."""

    training: set = dataclasses.field(default_factory=set)
    train_end: pd.Timestamp = pd.Timestamp.min
    labels: dict = dataclasses.field(default_factory=dict)
    fixed: dict = dataclasses.field(default_factory=dict)
    rows: dict = dataclasses.field(default_factory=dict)
    inputs: dict = dataclasses.field(default_factory=dict)

    def inspect(self, recipe, sample, held_out, hashes):
        """Checks issue times against the global training boundary."""
        frame, schema = sample._frame, sample._schema
        key = frame["unique_id"].iat[0]
        issue = frame["ds"].iat[recipe.context]
        if held_out:
            if self.train_end >= issue:
                raise ValueError("Validation must follow all training releases")
            targets = frame["ds"].iloc[-recipe.block_size :]
            labels = self.labels.setdefault(key, set())
            if labels.intersection(targets):
                raise ValueError("Overlapping validation targets")
            labels.update(targets)
        else:
            if (key, issue) in self.training:
                raise ValueError("Duplicate training window")
            self.training.add((key, issue))
            self.train_end = max(
                self.train_end, sample._cutoff, frame["ds"].iat[-1]
            )
            self._collect(sample)
        values = tuple(frame[name].iat[0] for name in schema.static)
        values += tuple(levels[0] for _, levels in schema.vocabulary)
        if self.fixed.setdefault(key, values) != values:
            raise ValueError("Static features changed between windows")
        for ds, digest in zip(frame["ds"], hashes, strict=True):
            if self.rows.setdefault((key, ds), digest) != digest:
                raise ValueError("Inconsistent overlapping window rows")

    def _collect(self, sample):
        """Keeps numeric inputs of dates that no earlier window has shown."""
        schema = sample._schema
        if not (schema.known or schema.past or schema.static):
            return
        key = sample._frame["unique_id"].iat[0]
        seen = self.inputs.setdefault(key, {})
        rows = zip(sample._frame["ds"], sample._grid.known[0], strict=True)
        seen |= {ds: row.copy() for ds, row in rows if ds not in seen}

    def series(self) -> list[np.ndarray]:
        """Returns the distinct training inputs of each series in order."""
        return [
            np.stack([self.inputs[key][ds] for ds in sorted(self.inputs[key])])
            for key in sorted(self.inputs)
        ]

    def validate(self, recipe):
        """Checks held-out block counts for all training series."""
        expected = {
            key: recipe.block_size * recipe.validation_windows
            for key, _ in self.training
            if recipe.validation_windows
        }
        if {key: len(rows) for key, rows in self.labels.items()} != expected:
            raise ValueError("Expected validation_windows per training ID")


def _fingerprint(sample, weights):
    """Hashes contents including releases but excluding per-window origins."""
    schema = sample._schema
    columns = ["unique_id", "ds", "y", "available_at"]
    if schema.known:
        columns.extend(("known_at", *schema.known))
    columns.extend((*schema.static, *schema.past))
    frame = sample._frame[columns]
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    digest = hashlib.sha256(hashes.tobytes())
    if schema.vocabulary:
        # Each local frame encodes all of its own static labels as zero.
        digest.update(json.dumps(schema.vocabulary).encode())
    if weights is not None:
        digest.update(weights.tobytes())
    return hashes, digest.digest()


@dataclasses.dataclass
class _Weights:
    """Stores each weighted target once, even for overlapping windows."""

    rows: dict = dataclasses.field(default_factory=dict)
    starts: list = dataclasses.field(default_factory=list)

    def add(self, sample, values, block):
        """Collects only the target rows and checks shared labels."""
        frame = sample._frame
        key = frame["unique_id"].iat[0]
        stamps = frame["ds"].iloc[-block:]
        for ds, value in zip(stamps, values[-block:], strict=True):
            if self.rows.setdefault((key, ds), value) != value:
                raise ValueError("Inconsistent overlapping target weights")
        self.starts.append(((key, stamps.iat[0]), (key, stamps.iat[-1])))

    def build(self, block, split):
        """Normalizes by scored occurrences without storing a dense matrix."""
        ordered = sorted(self.rows)
        lookup = {key: i for i, key in enumerate(ordered)}
        offsets = []
        for start, end in self.starts:
            if lookup[end] - lookup[start] != block - 1:
                raise ValueError("Overlapping targets on inconsistent grids")
            offsets.append(lookup[start])
        values = np.array([self.rows[key] for key in ordered])
        maximum = values.max()
        if maximum == 0:
            raise ValueError(
                f"sample_weight needs a positive {split} target weight"
            )
        values /= maximum
        windows = torch.from_numpy(values).unfold(0, block, 1)
        indices = torch.tensor(offsets)
        mass = windows.sum(dim=1)[indices]
        active = torch.nonzero(mass).flatten()
        if split == "training":
            values /= float(mass[active].mean()) / block
        else:
            values /= values.sum()
        return active, _Slices(windows, indices)


@dataclasses.dataclass
class _Slices:
    """Gathers weights in the minibatch order selected by the trainer."""

    windows: torch.Tensor
    offsets: torch.Tensor

    def __getitem__(self, indices):
        return self.windows[self.offsets[indices[1]]]


class _Categories:
    """Maps singleton label channels to the shared training vocabulary."""

    def __init__(self, local, fixed, embeddings):
        names = [name for name, _ in local.vocabulary]
        labels = pd.DataFrame(
            [values[-len(names) :] for values in fixed.values()],
            columns=names,
            dtype=object,
        )
        vocabulary = _ragged.vocabulary(labels, names)
        self.schema = _neural_categories.encoding(
            dataclasses.replace(local, vocabulary=vocabulary), embeddings
        )
        self.codes = tuple(
            {label: index for index, label in enumerate(levels)}
            for _, levels in vocabulary
        )
        self.indexed = bool(embeddings)
        self.width = sum(n for _, n in _neural_categories.widths(self.schema))

    def encode(self, channels, local):
        """Replaces singleton channels with global codes or indicators."""
        offset = channels.shape[-1] - len(self.codes)
        result = channels.new_zeros((*channels.shape[:-1], offset + self.width))
        result[..., :offset] = channels[..., :offset]
        for table, (_, levels) in zip(
            self.codes, local.vocabulary, strict=True
        ):
            index = table[levels[0]]
            if self.indexed:
                result[..., offset] = index
                offset += 1
            else:
                result[..., offset + index] = 1
                offset += len(table)
        return result

    def grid(self, grid, local):
        """Supplies the network builder with the global input layout."""
        known = self.encode(torch.from_numpy(grid.known), local)
        return dataclasses.replace(
            grid,
            known=known.numpy(),
            layout=_neural_panel.layout(self.schema),
            categories=_neural_panel.categories(self.schema),
        )


class Batches:
    """Adapts random access windows to the native minibatch training loop."""

    def __init__(
        self,
        model,
        train,
        validation,
        freq,
        known,
        past,
        static,
        categorical,
        sample_weight,
        validation_weight,
    ):
        self.model = model
        self.recipe = dataclasses.replace(
            model, validation_windows=0, stride=1, max_samples_per_ts=None
        )
        self.options = dict(
            freq=freq,
            known=known,
            past=past,
            static=static,
            categorical=categorical,
        )
        self.train = train
        self.holdout = () if validation is None else validation
        self.width = len(train)
        self.count = len(self.holdout)
        if not self.width:
            raise ValueError("Provide at least one training window")
        if not self.count and validation is not None:
            raise ValueError("Empty validation store")
        self.valid = torch.arange(self.width)
        self.validation = []
        self.weight_names = (sample_weight, validation_weight)
        accumulators = (_Weights(), _Weights())
        self.weights = None
        self.held_weights = None
        self.digests = []
        checks = _Checks()
        first, initial = self._read(train, 0, sample_weight)
        self.frame = first._frame
        self.schema = first._schema
        self.grid = first._grid
        self.cutoff = first._cutoff
        for index in range(self.width + self.count):
            sample, values = self._sample(index) if index else (first, initial)
            if values is not None:
                accumulators[index >= self.width].add(
                    sample, values, model.block_size
                )
            hashes, digest = _fingerprint(sample, values)
            checks.inspect(self.recipe, sample, index >= self.width, hashes)
            self.digests.append(digest)
            self.cutoff = max(self.cutoff, sample._cutoff)
        checks.validate(model)
        self.inputs = checks.series()
        self.categories = None
        if self.schema.vocabulary:
            # Validation is restricted to the same IDs and labels as training.
            self.categories = _Categories(
                self.schema, checks.fixed, model.static_embeddings
            )
            self.grid = self.categories.grid(self.grid, self.schema)
            self.schema = self.categories.schema
        if sample_weight is not None:
            self.valid, self.weights = accumulators[0].build(
                model.block_size, "training"
            )
        if validation_weight is not None:
            _, self.held_weights = accumulators[1].build(
                model.block_size, "validation"
            )
        snapshot = hashlib.sha256(b"".join(self.digests)).hexdigest()
        self.signature = f"{first._signature}:store={snapshot}"

    def _read(self, store, index, column):
        frame = store[index]
        recipe = self.recipe
        width = recipe.context + recipe.output_chunk_shift + recipe.block_size
        if (
            not isinstance(frame, pd.DataFrame)
            or len(frame) != width
            or "unique_id" not in frame
            or frame["unique_id"].nunique(dropna=False) != 1
        ):
            raise ValueError(f"Expected {width} dated rows from one series")
        sample = recipe.training_dataset(frame, **self.options)
        _neural_windows.check_targets(
            recipe.likelihood, sample._frame["y"].to_numpy()
        )
        if column is None:
            return sample, None
        aligned = _sample_weights.align(frame, sample._frame, column)
        return sample, aligned[column].to_numpy(dtype=float)

    def _sample(self, index):
        if len(self.train) != self.width or len(self.holdout) != self.count:
            raise ValueError("Window store length changed during training")
        if index < self.width:
            return self._read(self.train, index, self.weight_names[0])
        return self._read(
            self.holdout, index - self.width, self.weight_names[1]
        )

    def _example(self, index):
        sample, weights = self._sample(index)
        if self.digests[index] != _fingerprint(sample, weights)[1]:
            raise ValueError("Window contents changed during training")
        data = sample[0]
        channels = torch.cat((data["past_features"], data["future_features"]))
        if self.categories is not None:
            channels = self.categories.encode(channels, sample._schema)
        return (
            torch.cat((data["history"], data["target"])),
            channels,
        )

    def _load(self, positions):
        values, channels = zip(
            *(self._example(index) for index in positions), strict=True
        )
        return torch.stack(values), torch.stack(channels)

    def rows(self, grid) -> list[np.ndarray]:
        """Hands over the inputs read while checking the training windows."""
        del grid
        rows, self.inputs = self.inputs, []
        return rows

    def gather(self, indices, context, shift):
        """Loads the requested shuffled training positions."""
        if (context, shift) != (
            self.model.context,
            self.model.output_chunk_shift,
        ):
            raise ValueError("Mismatched window settings")
        return self._load(indices[1].tolist())

    @torch.inference_mode()
    def evaluate(self, network, rollout):
        """Scores validation forecasts in original target units."""
        recipe = self.model
        stop = self.width + self.count
        total = 0.0
        for start in range(self.width, stop, recipe.batch_size):
            indices = range(start, min(stop, start + recipe.batch_size))
            values, known = self._load(indices)
            forecast = rollout(
                recipe,
                network,
                values[:, : recipe.context],
                known,
                recipe.block_size,
            )
            labels = values[:, recipe.context :].numpy()
            errors = np.abs(forecast - labels)
            if self.held_weights is not None:
                selection = slice(start - self.width, indices.stop - self.width)
                errors *= self.held_weights[:, selection].numpy()
            total += float(errors.sum())
        if self.held_weights is not None:
            return total
        return total / (self.count * recipe.block_size)
