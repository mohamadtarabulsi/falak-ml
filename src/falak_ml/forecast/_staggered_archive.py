# SPDX-License-Identifier: SUL-1.0
"""Stores one checked predictor per distinct issue date."""

# Unpacking must verify the predictor settings and training histories.
# pylint: disable=protected-access

import dataclasses
import json
from pathlib import Path
import tempfile
import zipfile

import pandas as pd

from falak_ml.forecast import _bundles
from falak_ml.forecast import _limits
from falak_ml.forecast.predictor import Predictor

_LIMIT = 1 << 30
_FORMAT = "falak-staggered-1"


def save(path, groups, pool):
    """Writes an uncompressed archive atomically."""
    path = Path(path)
    manifest = {"format": _FORMAT, "pool": pool, "targets": list(groups)}
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        target = Path(directory) / "archive"
        nested = Path(directory) / "member"
        with zipfile.ZipFile(target, "w") as bundle:
            bundle.writestr("manifest.json", json.dumps(manifest))
            for index, predictor in enumerate(groups.values()):
                predictor.save(nested, data_only=True)
                bundle.write(nested, arcname=f"{index}.predictor")
        if target.stat().st_size > _LIMIT:
            raise _limits.TooLarge("Staggered predictor exceeds 1 GiB")
        target.replace(path)


def _settings(predictor):
    """Drops the scales of mase and rmsse, which each group measures itself."""
    config = predictor._config
    objective = dataclasses.replace(config.objective, scales=None)
    return dataclasses.replace(config, objective=objective)


def _check(groups, pool, panels):
    """Rebuilds the prefix selection from each target's original history."""
    config = _settings(next(iter(groups.values())))
    histories = []
    for ids, predictor in groups.items():
        if _settings(predictor) != config:
            raise ValueError("Inconsistent predictor settings")
        history = predictor._state.history
        histories.append(history.loc[history["unique_id"].isin(ids)])
    source = pd.concat(histories, ignore_index=True)
    for (ids, history, _), (keys, predictor) in zip(
        panels(source, config, pool), groups.items(), strict=True
    ):
        expected = history.reset_index(drop=True)
        actual = predictor._state.history.reset_index(drop=True)
        if ids != keys or not actual.equals(expected):
            raise ValueError("Inconsistent targets or training histories")


def _restore(bundle, panels, checkpoints=()):
    if any(
        item.compress_type != zipfile.ZIP_STORED
        or item.file_size != item.compress_size
        or item.flag_bits & 1
        for item in bundle.infolist()
    ):
        raise ValueError("Unexpected archive compression")
    metadata = json.loads(bundle.read("manifest.json"))
    entries = metadata["targets"]
    pool = metadata["pool"]
    if (
        metadata["format"] != _FORMAT
        or not isinstance(pool, bool)
        or not isinstance(entries, list)
        or not entries
        or bundle.namelist()
        != ["manifest.json"] + [f"{i}.predictor" for i in range(len(entries))]
    ):
        raise ValueError("Unexpected archive format")
    groups = {}
    seen = set()
    with tempfile.TemporaryDirectory() as directory:
        nested = Path(directory) / "predictor"
        for index, ids in enumerate(entries):
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(key, str) for key in ids)
                or len(set(ids)) != len(ids)
                or seen.intersection(ids)
            ):
                raise ValueError("Invalid target IDs")
            seen.update(ids)
            nested.write_bytes(bundle.read(f"{index}.predictor"))
            groups[tuple(ids)] = Predictor.load(nested, checkpoints=checkpoints)
    _check(groups, pool, panels)
    return groups, pool


def load(path, panels, *, checkpoints=()):
    """Reads fixed entry names and validates all group assignments."""
    if Path(path).stat().st_size > _LIMIT:
        raise ValueError("Staggered predictor exceeds 1 GiB")
    try:
        with _bundles.Bundle(path) as bundle:
            return _restore(bundle, panels, tuple(checkpoints))
    except (
        AttributeError,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        OverflowError,
        zipfile.BadZipFile,
    ) as exc:
        raise ValueError(
            f"Invalid staggered predictor archive ({exc})"
        ) from exc
