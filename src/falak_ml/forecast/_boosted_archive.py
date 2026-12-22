# SPDX-License-Identifier: SUL-1.0
"""Versioned numeric archives for fitted joint and distribution forecasts."""

import base64
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from falak_ml.forecast._boosted_outputs import Units
from falak_ml.forecast._boosted_schema import Schema
from falak_ml.forecast._boosted_trees import MAX_BYTES
from falak_ml.forecast._tree_tables import Forest


def dimensions(recipe, schema):
    """Bounds tree traversal work, outputs and model size for reusable fits."""
    options = recipe.options
    likelihood = getattr(recipe, "likelihood", "joint")
    levels = getattr(recipe, "levels", ())
    spec = recipe.model.spec
    count = 2 if likelihood == "gaussian" else len(levels)
    width = len(spec.lags) + 2 * len(spec.windows) + len(spec.ewm)
    known = len(schema.known) + 7 * recipe.model.calendar
    if likelihood == "joint":
        count = schema.horizon
        width += known * count
    else:
        width += known + 1
    if (
        options.rounds > 256
        or options.depth > 8
        or count > 128
        or width > 4096
        or spec.width > 1_000_000
        or len(levels) > 128
        or (getattr(recipe, "draws", None) or 0) > 10_000
        or count * int(options.rounds) * (2 ** (int(options.depth) + 1) - 1)
        > 1_500_000
    ):
        raise ValueError("Booster exceeds limits for reusable fits")
    return count, width


def _settings(recipe):
    """Only numeric and categorical options from the public builders."""
    options = recipe.options
    spec = recipe.model.spec
    result = {
        "engine": options.engine,
        "rounds": int(options.rounds),
        "depth": int(options.depth),
        "learning_rate": float(options.learning_rate),
        "seed": int(options.seed),
        "lags": list(map(int, spec.lags)),
        "windows": list(map(int, spec.windows)),
        "ewm": list(map(float, spec.ewm)),
        "calendar": bool(recipe.model.calendar),
        "scale": bool(recipe.model.scale),
    }
    if hasattr(recipe, "levels"):
        result.update(
            quantiles=list(recipe.levels), likelihood=recipe.likelihood
        )
        if recipe.draws is not None:
            result.update(samples=int(recipe.draws))
    if options.params:
        result["params"] = options.params
    return result


def metadata(recipe, schema):
    """Binds the forest to an exact feature order and output configuration."""
    return {
        "format": "falak-boosted-v1",
        "settings": _settings(recipe),
        "known": list(schema.known),
        "freq": schema.freq,
        "origin": schema.origin.isoformat(),
        "horizon": int(schema.horizon),
        "bridge": schema.bridge,
    }


def _encode(data):
    return json.dumps(
        data, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("ascii")


def write(path, recipe, schema, trees, units):
    """Stores little-endian numeric tables alongside the prediction schema."""
    data = metadata(recipe, schema)
    if recipe.model.scale:
        data["units"] = dataclasses.asdict(units)
    data["trees"] = [
        {
            "offset": tree.intercept,
            "nodes": base64.b64encode(
                tree.nodes.astype("<f8", copy=False).tobytes()
            ).decode("ascii"),
        }
        for tree in trees
    ]
    raw = _encode(data)
    if len(raw) > MAX_BYTES:
        raise ValueError("Booster archive exceeds the size limit")
    Path(path).write_bytes(raw)


def _decode(item, recipe, width):
    """Validates every forest before exposing it for prediction."""
    if not isinstance(item, dict) or item.keys() != {"offset", "nodes"}:
        raise ValueError("Invalid tree metadata")
    offset = item["offset"]
    if not isinstance(offset, float) or not np.isfinite(offset):
        raise ValueError("Invalid tree offset")
    binary = base64.b64decode(item["nodes"], validate=True)
    nodes = np.frombuffer(binary, dtype="<f8").reshape(-1, 3)
    maximum = recipe.options.rounds * (2 ** (recipe.options.depth + 1) - 1)
    if len(nodes) > maximum:
        raise ValueError("Too many nodes for fitted tree count and depth")
    forest = Forest(nodes, offset, width, False, recipe.options.engine)
    if len(forest.roots) != recipe.options.rounds:
        raise ValueError("Incorrect number of trees")
    return forest


def _units(item, recipe):
    """Requires the numbers of each series exactly when a model uses them."""
    if (item is None) == recipe.model.scale:
        raise ValueError("Expected averages and spreads for scaled models only")
    if item is None:
        return Units()
    return Units(**{key: tuple(values) for key, values in item.items()})


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate archive fields")
    return fields


def read(path, builder):
    """Checks version, configuration, table dimensions and archive size."""
    with Path(path).open("rb") as source:
        raw = source.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Booster archive exceeds the size limit")
    try:
        data = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(data, dict) or data["format"] != "falak-boosted-v1":
            raise ValueError("Unsupported format")
        rows = data.pop("trees")
        units = data.pop("units", None)
        # Files from before 0.7 hold models of the raw targets.
        data["settings"].setdefault("scale", False)
        if (
            not isinstance(data["known"], list)
            or not isinstance(data["origin"], str)
            or len(data["origin"]) > 48
        ):
            raise ValueError("Invalid schema")
        schema = Schema(
            tuple(data["known"]),
            pd.Timestamp(data["origin"]),
            data["freq"],
            data["horizon"],
            data["bridge"],
        )
        recipe = builder(data["settings"])
        if _encode(data) != _encode(metadata(recipe, schema)):
            raise ValueError("Unexpected metadata")
        count, width = dimensions(recipe, schema)
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError("Unexpected output count")
        trees = tuple(_decode(row, recipe, width) for row in rows)
        return recipe, schema, trees, _units(units, recipe)
    except (
        TypeError,
        AttributeError,
        ValueError,
        KeyError,
        OverflowError,
        IndexError,
        RecursionError,
    ) as exc:
        raise ValueError("Invalid fitted booster archive") from exc
