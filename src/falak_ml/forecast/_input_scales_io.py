# SPDX-License-Identifier: SUL-1.0
"""Stores the usual level of each scaled input with a fitted model."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _input_scales as _scales
from falak_ml.forecast import _ragged


def shapes(fields: _ragged.Schema, size: int) -> dict[str, tuple[int, ...]]:
    """Sizes the stored levels for a number of series."""
    count = len(_scales.selected(fields))
    if not count:
        return {}
    return {
        "input_center": (size, count),
        "input_spread": (size, count),
        "input_typical": (count,),
        "input_low": (count,),
        "input_high": (count,),
    }


def arrays(fields: _ragged.Schema, ids: abc.Sequence[str]) -> dict:
    """Collects the levels of the series that a model still forecasts."""
    if not isinstance(fields, _scales.Scaled):
        return {}
    center, spread = fields.scales.rows(ids)
    return {
        "input_center": center,
        "input_spread": spread,
        "input_typical": fields.scales.typical,
        "input_low": fields.scales.low,
        "input_high": fields.scales.high,
    }


def check(fields: _ragged.Schema, values: dict[str, np.ndarray]) -> None:
    """Rejects stored spreads that could not come from training."""
    if isinstance(fields, _scales.Scaled) and (
        (values["input_spread"] <= 0).any()
        or (values["input_typical"] <= 0).any()
        or (values["input_low"] > values["input_high"]).any()
    ):
        raise ValueError("Expected positive input spreads and ordered limits")


def declare(source: _ragged.Schema, scaled: tuple[str, ...]) -> _ragged.Schema:
    """Rebuilds stored roles before the levels themselves are read."""
    if not scaled:
        return source
    inputs = source.known + source.past
    columns = inputs + source.static + tuple(n for n, _ in source.vocabulary)
    if (
        len(set(scaled)) != len(scaled)
        or not set(scaled) <= set(inputs)
        or any(_scales.column(name) in columns for name in scaled)
    ):
        raise ValueError("Invalid scaled inputs")
    count = len(scaled)
    empty = _scales.Scales(
        scaled,
        pd.Index([], dtype=object),
        np.empty((0, count)),
        np.empty((0, count)),
        *np.ones((3, count)),
    )
    return _scales.schema(source, empty)


def restore(
    fields: _ragged.Schema, ids: abc.Sequence[str], values: dict
) -> _ragged.Schema:
    """Combines the declared roles with the stored levels."""
    if not isinstance(fields, _scales.Scaled):
        return fields
    scales = _scales.Scales(
        fields.scales.names,
        pd.Index(ids),
        values["input_center"],
        values["input_spread"],
        values["input_typical"],
        values["input_low"],
        values["input_high"],
    )
    return dataclasses.replace(fields, scales=scales)
