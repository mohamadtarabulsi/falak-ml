# SPDX-License-Identifier: SUL-1.0
"""Bounded archives of released observations and fitted delay groups."""

import dataclasses
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from falak_ml.forecast import _delayed_grid
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _limits
from falak_ml.forecast import _predictor_io as archive
from falak_ml.forecast import _predictor_models as models
from falak_ml.forecast import _predictor_tables as tables
from falak_ml.forecast import persistence
from falak_ml.forecast import persistence_schema
from falak_ml.forecast import _staggered_training
from falak_ml.forecast.fitted import FittedRegression

# pylint: disable=protected-access
_FORMAT = "falak.delayed.1"
_MANIFEST = "delayed.json"


def _metadata(grid):
    """Records selected columns, never the original source or pending rows."""
    options = grid.options()
    options["known_by_horizon"] = grid.schema.known_by_horizon
    data = {
        "format": _FORMAT,
        "origin": grid.origin,
        "options": options,
        "recipe": models.encode(grid.recipe),
        "history": tables.text(grid.observations),
    }
    return json.dumps(
        data, allow_nan=False, default=archive._scalar, separators=(",", ":")
    )


def _plain(grid, gap, member):
    """Stores the selected leads in the standard fitted regression format."""
    schema = dataclasses.replace(
        grid.schema, known_by_horizon=member._schema.known_by_horizon
    )
    start = 1 if grid.recipe.strategy == "recursive" else gap + 1
    leads = range(start, gap + grid.horizon + 1)
    schema = input_scales.like(member._schema, schema)
    return dataclasses.replace(member, _schema=schema, _leads=leads)


def save(path, state):
    """Writes members atomically, retaining any earlier file on failure."""
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        target = Path(directory) / "bundle"
        nested = Path(directory) / "fit"
        with zipfile.ZipFile(target, "w") as bundle:
            bundle.writestr(_MANIFEST, _metadata(state.grid))
            for gap, member in sorted(state.members.items()):
                persistence.save_regression(
                    _plain(state.grid, gap, member), nested, data_only=True
                )
                bundle.write(nested, f"{gap}.model")
        if target.stat().st_size > archive._LIMIT:
            raise _limits.TooLarge("Predictor archive exceeds 1 GiB")
        target.replace(path)


def _restore_grid(data, member):
    """Recomputes each bridge from the archived release calendar."""
    options = data["options"]
    if set(options) != {
        "freq",
        "known",
        "static",
        "categorical",
        "past",
        "sample_weight",
        "known_by_horizon",
        "horizon",
    }:
        raise ValueError("Invalid delayed options")
    options["known_by_horizon"] = dict(options["known_by_horizon"])
    recipe = models.decode(member._model, data["recipe"])
    history = archive._frame(data["history"])
    grid = _delayed_grid.prepare(
        history, recipe, origin=data["origin"], **options
    )
    if len(grid.observations) != len(history):
        raise ValueError("Unexpected pending rows in saved history")
    return grid


def _member(grid, gap, member, latest):
    """Checks that the nested model belongs to this group and issue date."""
    plan = tuple(
        (lead + gap, names) for lead, names in grid.schema.known_by_horizon
    )
    schema = dataclasses.replace(grid.schema, known_by_horizon=plan)
    ids = grid.bridges.index[grid.bridges == gap]
    expected = latest.loc[ids]
    first = 1 if grid.recipe.strategy == "recursive" else gap + 1
    leads = range(first, gap + grid.horizon + 1)
    if (
        input_scales.supplied(member._schema) != schema
        or member._ids != tuple(ids)
        or tuple(member._leads) != tuple(leads)
        or not (expected["origin"] == member.origin).all()
        or not np.array_equal(expected["y"], member._reference)
        or persistence_schema._description(member._model)
        != persistence_schema._description(grid.recipe)
    ):
        raise ValueError("Inconsistent delayed predictor member")
    fields = _staggered_training.AsOf(
        **dataclasses.asdict(schema), cutoff=grid.origin
    )
    fields = input_scales.like(member._schema, fields)
    return dataclasses.replace(member, _schema=fields, _model=grid.recipe)


def _read(bundle, name, nested):
    """Reads a validated regression archive without extracting ZIP paths."""
    nested.write_bytes(bundle.read(name))
    member = persistence.load_regression(nested)
    if not isinstance(member, FittedRegression):
        raise ValueError("Expected a regression without target transforms")
    return member


def load(path):
    """Validates the archive and restores the shared issue-time cutoff."""
    with archive.checked(), archive.open_bundle(path) as bundle:
        if any(
            item.compress_type != zipfile.ZIP_STORED
            or item.file_size != item.compress_size
            or item.flag_bits & 1
            for item in bundle.infolist()
        ):
            raise ValueError("Unexpected delayed predictor storage format")
        data = json.loads(bundle.read(_MANIFEST))
        names = bundle.namelist()
        if data["format"] != _FORMAT or len(names) < 2:
            raise ValueError("Unknown or incomplete delayed predictor")
        with tempfile.TemporaryDirectory() as directory:
            nested = Path(directory) / "member"
            first = _read(bundle, names[1], nested)
            grid = _restore_grid(data, first)
            gaps = sorted(grid.bridges.unique())
            if names != [_MANIFEST, *(f"{gap}.model" for gap in gaps)]:
                raise ValueError("Unexpected delay groups")
            members = {}
            latest = grid.latest
            for index, gap in enumerate(gaps, start=1):
                member = (
                    first if index == 1 else _read(bundle, names[index], nested)
                )
                members[int(gap)] = _member(grid, int(gap), member, latest)
    return _delayed_grid.State(grid, members)
