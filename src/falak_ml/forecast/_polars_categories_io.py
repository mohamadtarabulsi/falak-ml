# SPDX-License-Identifier: SUL-1.0
"""Archive a Polars predictor with its original categorical roles."""

from __future__ import annotations

from pathlib import Path

from falak_ml.forecast import (
    polars_archive,
    polars_input,
    polars_persistence,
    polars_schema,
)
from falak_ml.forecast._polars_categories import Schema
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_fitted import PolarsFitted

# pylint: disable=protected-access


def restore_schema(metadata: dict, model: PolarsFitted) -> Schema:
    """Require indicator names to match the saved numeric feature roles."""
    if (
        not isinstance(metadata, dict)
        or set(metadata) != {"known", "past", "static", "levels", "format"}
        or metadata["format"] != "one-hot-v1"
    ):
        raise ValueError("Invalid categorical metadata")
    levels = metadata["levels"]
    if not isinstance(levels, dict) or any(
        not isinstance(values, list) for values in levels.values()
    ):
        raise ValueError("Invalid categorical levels")
    fields = model._plan.fields
    source = polars_input.columns(
        metadata["known"],
        metadata["past"],
        metadata["static"],
        (),
        fields.groups,
    )
    schema = Schema(
        source,
        tuple((name, tuple(labels)) for name, labels in levels.items()),
        bool(model._plan.known_by_horizon),
    )
    for role in ("known", "past", "static"):
        if schema.expand(getattr(source, role)) != getattr(fields, role):
            raise ValueError("Inconsistent categorical indicator names")
    return schema


def describe_schema(schema: Schema) -> dict:
    """Record original column names and ordered category vocabularies."""
    return {
        "known": schema.fields.known,
        "past": schema.fields.past,
        "static": schema.fields.static,
        "levels": dict(schema.entries),
        "format": "one-hot-v1",
    }


def _restore(block: bytes, payload: bytes) -> tuple[PolarsFitted, Schema]:
    data = polars_archive.decode(block)
    metadata = data.pop("categorical")
    common = polars_persistence.unpack_models(data, payload)
    for key in ("plan", "models", "reserved", "names"):
        del data[key]
    model = polars_persistence.restore_state(data, *common)
    return model, restore_schema(metadata, model)


def save(model: PolarsFitted, schema: Schema, path: str | Path) -> None:
    """Validate the full predictor before replacing an existing archive."""
    data = polars_persistence.describe_state(model)
    data.update(
        plan=polars_schema.describe(model._plan),
        names=model.feature_names,
        reserved=sorted(model._reserved),
        categorical=describe_schema(schema),
    )
    block, payload = polars_archive.pack(data, model.estimators, model._plan)
    _restore(block, payload)
    polars_archive.write(Path(path), block, payload)


def load(path: str | Path) -> tuple[PolarsFitted, Schema]:
    """Read a checked numeric archive and reconstruct feature labels."""
    engine = _library("polars")
    try:
        return _restore(*polars_archive.read(Path(path)))
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        ArithmeticError,
        RecursionError,
        engine.exceptions.PolarsError,
    ) as exc:
        raise ValueError(f"Invalid categorical Polars archive: {exc}") from exc
