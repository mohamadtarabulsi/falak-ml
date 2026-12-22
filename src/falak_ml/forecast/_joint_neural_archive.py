# SPDX-License-Identifier: SUL-1.0
"""Persists portable joint-model arrays and checks their training schema."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import re
import zipfile

import numpy as np
import pandas as pd
import torch

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _joint_neural_backend as backend
from falak_ml.forecast import _joint_neural_data as datasets
from falak_ml.forecast import _neural_custom
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _neural_files
from falak_ml.forecast import _neural_scaling
from falak_ml.forecast import _neural_windows as windows


def _checksum(metadata, arrays):
    """Binds the numeric arrays to the model's target and covariate order."""
    digest = hashlib.sha256(metadata.encode())
    for key, array in sorted(arrays.items()):
        digest.update(json.dumps([key, array.shape, array.dtype.str]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def save(model, network, path):
    """Writes the architecture, schema, diagnostics and frozen weights."""
    schema = dataclasses.asdict(model.schema)
    for key in ("cutoff", "end"):
        schema[key] = schema[key].isoformat()
    metadata = json.dumps(
        {
            "format": "falak.joint.v1",
            "recipe": dataclasses.asdict(model.recipe),
            "schema": schema,
            "training": dataclasses.asdict(model.training),
        },
        allow_nan=False,
    )
    arrays = {
        name: value.detach().cpu().numpy()
        for name, value in network.state_dict().items()
    }
    arrays["checksum"] = np.asarray(_checksum(metadata, arrays))
    arrays["metadata"] = np.asarray(metadata)
    _neural_files.save(pathlib.Path(path), arrays)


def _names(values):
    if (
        not isinstance(values, list)
        or not all(isinstance(name, str) and name.strip() for name in values)
        or values != sorted(set(values))
    ):
        raise ValueError("Expected ordered names")
    return tuple(values)


def _schema(values):
    for name in ("targets", "known"):
        values[name] = _names(values[name])
    for name in ("cutoff", "end"):
        stamp = pd.Timestamp(values[name])
        if pd.isna(stamp) or stamp.tz is not None:
            raise ValueError("Invalid date")
        values[name] = stamp
    fields = pooled.restore({"fields": values}, values["freq"], values["known"])
    values.update(
        static=fields.static, past=fields.past, vocabulary=fields.vocabulary
    )
    schema = datasets.Schema(**values)
    if (
        len(schema.targets) < 2
        or not isinstance(schema.freq, str)
        or _frequencies.rule(schema.freq).n <= 0
        or schema.end > schema.cutoff
        or not re.fullmatch("[a-f0-9]{64}", schema.digest)
    ):
        raise ValueError("Invalid panel schema")
    return schema


def _valid_history(summary, highest: float) -> bool:
    """Checks the training loss and the learning rate of each epoch."""
    return (
        len(summary.train_loss) == len(summary.learning_rates)
        and len(summary.train_loss) in (0, summary.epochs_run)
        and all(
            loss is None or isinstance(loss, float) and np.isfinite(loss)
            for loss in summary.train_loss
        )
        and all(
            isinstance(rate, float) and 0 <= rate <= highest
            for rate in summary.learning_rates
        )
    )


def _training(recipe, values):
    values["validation_mae"] = tuple(values["validation_mae"])
    for key in ("train_loss", "learning_rates"):
        if key in values:
            values[key] = tuple(values[key])
    summary = windows.Training(**values)
    if (
        summary.device not in {"cpu", "cuda", "mps"}
        or not isinstance(summary.best_epoch, int)
        or isinstance(summary.best_epoch, bool)
        or not isinstance(summary.epochs_run, int)
        or isinstance(summary.epochs_run, bool)
        or not 1 <= summary.best_epoch <= summary.epochs_run <= recipe.epochs
        or not _valid_history(summary, recipe.learning_rate)
        or summary.stopped_by
        not in (None, "time_limit", "callback", "patience")
        or len(summary.validation_mae)
        != (summary.epochs_run if recipe.validation_windows else 0)
        or not all(
            np.isfinite(error) and error >= 0
            for error in summary.validation_mae
        )
    ):
        raise ValueError("Invalid training diagnostics")
    return summary


def _restore(recipe, schema, arrays):
    """Checks shapes before materializing a model on CPU."""
    size = len(schema.targets)
    layout = pooled.layout(schema.fields)
    features = size * (len(schema.known) + sum(layout)) + (
        7 if recipe.calendar else 0
    )
    with torch.device("meta"):
        model = backend.network(recipe, size, features, layout)
    columns = _neural_scaling.Columns.of(recipe, schema.fields)
    _neural_scaling.attach(model, columns, arrays)
    expected = model.state_dict()
    if arrays.keys() != expected.keys():
        raise ValueError("Invalid parameter names")
    weights = {}
    for key, array in arrays.items():
        value = torch.from_numpy(array)
        if (
            value.shape != expected[key].shape
            or value.dtype != expected[key].dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Invalid weights")
        weights[key] = value
    model.load_state_dict(weights, assign=True)
    return model.eval().requires_grad_(False)


def load(path, factory):
    """Validates the archive and reconstructs the recipe and CPU network."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("Duplicate entries")
            arrays = dict(archive.items())
        metadata = arrays.pop("metadata").item()
        checksum = arrays.pop("checksum").item()
        if not isinstance(metadata, str) or checksum != _checksum(
            metadata, arrays
        ):
            raise ValueError("Checksum mismatch")
        config = json.loads(metadata)
        if config["format"] != "falak.joint.v1":
            raise ValueError("Unknown archive version")
        recipe = factory(**_neural_custom.saved(config["recipe"])).recipe
        schema = _schema(config["schema"])
        summary = _training(recipe, config["training"])
        return recipe, schema, summary, _restore(recipe, schema, arrays)
    except (
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        OverflowError,
        EOFError,
        zipfile.BadZipFile,
    ) as error:
        raise ValueError("Invalid joint neural archive") from error
