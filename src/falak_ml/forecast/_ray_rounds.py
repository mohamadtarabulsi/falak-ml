# SPDX-License-Identifier: SUL-1.0
"""Driver-side numeric round checkpoints for a single Ray XGBoost job."""

import dataclasses
import hashlib
import importlib
import os
import pathlib
import struct
import tempfile

import numpy as np
import pandas as pd

from falak_ml import _output
from falak_ml.forecast import _distributed_xgboost as xgb
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _tree_tables as trees
from falak_ml.forecast import _validation
from falak_ml.forecast.panel import _series_ids

# All sizes and shapes are checked before constructing a numeric tree.
_HEADER = struct.Struct("<4s32sI")
_TREE = struct.Struct("<dI")
_MAX_BYTES = 128 * 1024**2
_CHECKSUM = 32


def _add(digest, array):
    """Separates shaped arrays even when their flattened bytes coincide."""
    data = np.ascontiguousarray(array, dtype="<f8")
    digest.update(str(data.shape).encode())
    digest.update(data)


def fingerprint(frame, state, arrays):
    """Hashes eligible rows, weights and bounded inference state on workers."""
    digest = hashlib.sha256(repr(state.ids).encode())
    names = ["ds", "available_at", "known_at", "past_at"]
    names = [name for name in names if name in frame]
    # A shard rebuilt from a Ray Dataset can hold its rows in another order.
    dates = frame[names].assign(unique_id=_series_ids(frame))
    dates = dates.sort_values(["unique_id", "ds"])
    for name in names:
        digest.update(name.encode())
        digest.update(
            pd.util.hash_pandas_object(dates[name], index=False).to_numpy()
        )
    for field in dataclasses.fields(state.context):
        _add(digest, getattr(state.context, field.name))
    _add(digest, state.reference)
    for lead, features, weights in arrays:
        digest.update(str(lead).encode())
        _add(digest, features)
        _add(digest, weights)
    return digest.digest()


def validate(path, interval, resume, settings):
    """Checks the opt-in controls before dispatching preprocessing tasks."""
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    _validation.positive(interval, "checkpoint_every")
    if path is None:
        if resume:
            raise ValueError("resume requires a checkpoint path")
        return None
    if settings["subsample"] != 1:
        raise ValueError("Ray checkpoints require subsample=1")
    path = pathlib.Path(path)
    if resume:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected an existing regular checkpoint file")
    elif os.path.lexists(path):
        raise FileExistsError(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(path.parent)
    return path


def _read(path, signature, count, width, total):
    """Loads complete prefixes only. Never passes file contents to XGBoost."""
    size = path.stat().st_size
    if size > _MAX_BYTES or size < _HEADER.size + _CHECKSUM:
        raise ValueError("Invalid Ray checkpoint size")
    with path.open("rb") as stream:
        data = stream.read(size)
    body = memoryview(data)[:-_CHECKSUM]
    if len(data) != size or hashlib.sha256(body).digest() != data[-_CHECKSUM:]:
        raise ValueError("Invalid Ray checkpoint checksum")
    magic, stored, models = _HEADER.unpack_from(body)
    if magic != b"FRX1" or not 1 <= models <= count:
        raise ValueError("Invalid Ray checkpoint header")
    if stored != signature:
        raise ValueError("Checkpoint inputs or training settings changed")
    offset = _HEADER.size
    result = []
    for index in range(models):
        if offset + _TREE.size > len(body):
            raise ValueError("Incomplete Ray checkpoint")
        base, rows = _TREE.unpack_from(body, offset)
        offset += _TREE.size
        end = offset + 24 * rows
        if (
            not 0 < rows <= 511 * total
            or end > len(body)
            or not np.isfinite(base)
        ):
            raise ValueError("Invalid Ray checkpoint dimensions or intercept")
        nodes = np.frombuffer(body[offset:end], dtype="<f8").reshape(rows, 3)
        model = trees.Forest(nodes, base, width, False, "xgboost")
        if len(model.roots) > total or (
            index + 1 < models and len(model.roots) != total
        ):
            raise ValueError("Invalid Ray checkpoint round counts")
        result.append(model)
        offset = end
    if offset != len(body):
        raise ValueError("Trailing data in Ray checkpoint")
    return result


def _write(path, signature, models, replace):
    """Publishes a complete snapshot only after every rank finished."""
    size = (
        _HEADER.size
        + _CHECKSUM
        + sum(_TREE.size + model.nodes.nbytes for model in models)
    )
    if size > _MAX_BYTES:
        raise ValueError("Ray checkpoint exceeds 128 MiB")
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = pathlib.Path(folder) / "rounds"
        with staged.open("wb") as stream:
            header = _HEADER.pack(b"FRX1", signature, len(models))
            stream.write(header)
            digest.update(header)
            for model in models:
                info = _TREE.pack(model.intercept, len(model.nodes))
                nodes = np.ascontiguousarray(model.nodes, dtype="<f8")
                stream.write(info)
                stream.write(nodes)
                digest.update(info)
                digest.update(nodes)
            stream.write(digest.digest())
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(staged, path)
        else:
            _output.publish(staged, path)


@dataclasses.dataclass
class Progress:
    """Tracks completed leads and the prefix of the next booster."""

    path: pathlib.Path | None
    signature: bytes
    settings: dict
    interval: int
    models: list[trees.Forest]

    def pending(self, count):
        """Yields only untrained chunks, in increasing lead order."""
        total = self.settings["n_estimators"]
        while True:
            index = len(self.models)
            prior = None
            remaining = total
            if index and len(self.models[-1].roots) < total:
                index -= 1
                prior = self.models[index]
                remaining -= len(prior.roots)
            if index == count:
                return
            batch = dict(
                self.settings, n_estimators=min(self.interval, remaining)
            )
            if prior is not None:
                batch["base_score"] = 0.0
            yield index, batch, prior

    def record(self, prior, correction):
        """Appends only trees learned against the previous raw predictions."""
        existing = bool(self.models)
        model = xgb.append(prior, correction)
        if prior is None:
            self.models.append(model)
        else:
            self.models[-1] = model
        if self.path:
            _write(self.path, self.signature, self.models, existing)


def start(path, interval, resume, recipe, settings, workers, signatures, count):
    """Binds the model contract, worker layout and ordered input summaries."""
    if path is None:
        return Progress(None, b"", settings, settings["n_estimators"], [])
    version = importlib.import_module("xgboost").__version__
    model = dataclasses.replace(recipe.model, estimator=None)
    contract = dataclasses.replace(recipe, model=model)
    config = (contract, sorted(settings.items()), workers, version)
    signature = hashlib.sha256(
        repr(config).encode() + b"".join(signatures)
    ).digest()
    models = []
    if resume:
        width = len(design.feature_names(recipe.model, recipe.schema))
        models = _read(path, signature, count, width, settings["n_estimators"])
    return Progress(path, signature, settings, int(interval), models)
