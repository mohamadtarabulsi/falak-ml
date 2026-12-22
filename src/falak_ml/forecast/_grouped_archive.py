# SPDX-License-Identifier: SUL-1.0
"""Grouped regression settings, publication dates and fitted weights."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from falak_ml.forecast import _grouped_design as design
from falak_ml.forecast import _validation, polars_archive
from falak_ml.forecast.persistence_schema import (
    _fields,
    _integer,
    _sequence,
)
from falak_ml.forecast.polars_schema import _parse_requests, _requests

_FORMAT = "falak.grouped-regression"
_DATES = {"ds", "available_at", "known_at"}
_FIELDS = (
    "format version horizon strategy origin trained_at names others sizes "
    "groups known freq missing history models"
)


def _encode(group):
    """Retain the order of a group's lag expressions and label columns."""
    return {
        "transforms": _requests(tuple(group.lag_transforms.items())),
        "partition_by": group.partition_by,
        "groupby": group.groupby,
        "time_agg": group.time_agg,
    }


def _decode(group):
    _fields(group, "transforms partition_by groupby time_agg")
    labels = group["groupby"]
    return design.LagGroup(
        _parse_requests(group["transforms"]),
        partition_by=_sequence(group["partition_by"]),
        groupby=None if labels is None else _sequence(labels),
        time_agg=group["time_agg"],
    )


def _history(raw, config):
    """Revalidate every key, calendar, publication and input column."""
    expected = {"unique_id", "ds", "available_at", "y", *config.static}
    if config.inputs:
        expected.update(("known_at", *config.inputs))
    if not isinstance(raw, dict) or set(raw) != expected:
        raise ValueError("Invalid grouped history columns")
    columns = {}
    for name, values in raw.items():
        if not isinstance(values, list) or not values:
            raise ValueError("Missing historical observations")
        if name in _DATES:
            if not all(_integer(value) for value in values):
                raise ValueError("Invalid publication dates")
            values = pd.to_datetime(values, unit="ns")
        columns[name] = values
    return config.history(pd.DataFrame(columns))


def _plan(horizon, strategy):
    if strategy not in ("direct", "recursive"):
        raise ValueError("Invalid strategy")
    count = horizon if strategy == "direct" else 1
    return SimpleNamespace(
        strategy=strategy, training_leads=range(1, count + 1)
    )


def _restore(metadata, payload):
    """Check schema and weights before regenerating the lead designs."""
    data = polars_archive.decode(metadata)
    _fields(data, _FIELDS)
    if (
        data["format"] != _FORMAT
        or not _integer(data["version"])
        or data["version"] != 1
    ):
        raise ValueError("Unsupported grouped format or version")
    horizon = _validation.positive(data["horizon"], "horizon")
    plan = _plan(horizon, data["strategy"])
    sizes = _sequence(data["sizes"])
    names = [_sequence(data["names"])]
    names.extend(_sequence(item) for item in _sequence(data["others"]))
    width = len(names[0])
    if (
        len(sizes) != len(plan.training_leads)
        or len(sizes) != len(names)
        or any(not _integer(n) or n <= 0 for n in sizes)
        or not 1 <= width <= 4096
        or any(len(item) != width for item in names)
    ):
        raise ValueError("Invalid lead layout")
    _fields(data["models"], "grouped")
    models = polars_archive.unpack(data["models"], payload, plan, width)
    config = design.Config(
        tuple(_decode(group) for group in _sequence(data["groups"])),
        _sequence(data["known"]),
        data["freq"],
        data["missing"],
    )
    rows, origin = _history(data["history"], config)
    if not all(_integer(data[key]) for key in ("origin", "trained_at")):
        raise ValueError("Invalid cutoffs")
    trained_at = pd.Timestamp(data["trained_at"], unit="ns")
    if (
        origin.value != data["origin"]
        or pd.isna(trained_at)
        or origin < trained_at
    ):
        raise ValueError("Invalid chronology")
    batch = design.Design(rows, config)
    for lead, expected in enumerate(names, 1):
        if tuple(batch.features(lead)[0]) != expected:
            raise ValueError("Invalid grouped feature names")
    return {
        "horizon": horizon,
        "strategy": plan.strategy,
        "origin": origin,
        "feature_names": dict(enumerate(names, 1)),
        "training_rows": dict(enumerate(sizes, 1)),
        "_config": config,
        "_history": rows,
        "_models": models["grouped"],
        "_trained_at": trained_at,
    }


def save(path, fitted):
    """Validate a complete round trip before replacing an existing archive."""
    # pylint: disable=protected-access
    config = fitted._config
    plan = _plan(fitted.horizon, fitted.strategy)
    history = {}
    for name, values in fitted._history.items():
        if name in _DATES:
            values = values.astype("datetime64[ns]").astype("int64")
        history[name] = values.tolist()
    keys = plan.training_leads
    data = {
        "format": _FORMAT,
        "version": 1,
        "horizon": fitted.horizon,
        "strategy": fitted.strategy,
        "origin": fitted.origin.value,
        "trained_at": fitted._trained_at.value,
        "names": fitted.feature_names[1],
        "others": [fitted.feature_names[key] for key in keys[1:]],
        "sizes": [fitted.training_rows[key] for key in keys],
        "groups": [_encode(group) for group in config.groups],
        "known": config.known,
        "freq": config.freq,
        "missing": config.missing,
        "history": history,
    }
    blocks = polars_archive.pack(data, {"grouped": fitted._models}, plan)
    _restore(*blocks)
    polars_archive.write(Path(path), *blocks)


def load(path):
    """Verify the checksum and read only registered lag and model kinds."""
    try:
        return _restore(*polars_archive.read(Path(path)))
    except (
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise ValueError("Invalid grouped regression archive") from exc
