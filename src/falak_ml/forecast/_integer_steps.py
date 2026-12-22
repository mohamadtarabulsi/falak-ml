# SPDX-License-Identifier: SUL-1.0
"""Let a predictor read and return whole-number time steps.

The configuration keeps the label at the epoch. Each public call runs on a
copy without it, which works with timestamps, and its results are converted
back to integers.
"""

from collections import abc
import copy
import dataclasses
import functools
import inspect
import re
from typing import TypeVar

import numpy as np
import pandas as pd

from falak_ml.forecast import _ended
from falak_ml.forecast import _frequencies, _types
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.step_index import StepIndex

# The predictor and its clock share private state and conversions.
# pylint: disable=protected-access

_Class = TypeVar("_Class", bound=type)
_TABLES = ("data", "tuning_data", "history", "future")
_GRID = ("ds", "origin", "train_end")
_UNCHANGED = ("close", "persist", "save", "unpersist")
_ANCHORS = ("candidates", "fit", "fit_quantiles", "fit_single")
_STAMP = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?")


def split(freq: _types.Freq) -> tuple[str, int | None]:
    """Returns a pandas frequency and the first integer label, if any."""
    if isinstance(freq, (int, np.integer)) and not isinstance(freq, bool):
        clock = StepIndex(step=int(freq))
        return clock.freq, clock.start
    return _frequencies.normalize(freq), None


def _whole(item: object) -> bool:
    """Recognizes integers and short digit strings, but not 20240131."""
    if isinstance(item, str):
        return re.fullmatch(r"[+-]?\d{1,7}", item) is not None
    return isinstance(item, (int, np.integer)) and not isinstance(item, bool)


def discover(
    data: DataSource, freq: _types.Freq | None
) -> tuple[pd.DataFrame, _types.Freq | None]:
    """Reads the most common distance between integer labels if unset."""
    frame = read_data(data)
    if freq is not None or "ds" not in frame or frame.empty:
        return frame, freq
    if not all(map(_whole, frame["ds"])):
        return frame, freq
    labels = pd.Series([int(item) for item in frame["ds"]])
    keys = frame["unique_id"] if "unique_id" in frame else np.zeros(len(frame))
    order = np.lexsort((labels, pd.factorize(keys)[0]))
    gaps = labels.iloc[order].groupby(np.asarray(keys)[order]).diff()
    gaps = gaps[gaps > 0]
    if gaps.empty:
        raise ValueError("Pass freq, since no series has two time steps")
    return frame, int(gaps.mode().iloc[0])


def _clock(config, data=None) -> StepIndex:
    """Rebuilds the index, moving its grid onto the first training label."""
    step = _frequencies.rule(config.freq).nanos
    start = config.start
    if data is not None and "ds" in data and len(data):
        # Reading the label through an index also checks its type.
        first = StepIndex()._distance(data["ds"].iloc[0], False)
        start = first % step
    return StepIndex(start, step)


def _encoded(clock: StepIndex, name: str, value: object) -> object:
    """Converts one argument that holds time labels."""
    if value is None:
        return None
    if name in _TABLES:
        return clock.encode(value)
    if name == "as_of":
        return pd.Timestamp(clock._distance(value, True), unit="ns")
    if isinstance(value, pd.DataFrame):
        stamps = [clock.stamp(label) for label in value["origin"]]
        return value.assign(origin=pd.DatetimeIndex(stamps))
    return pd.DatetimeIndex([clock.stamp(label) for label in value])


def _decoded(clock: StepIndex, value: object) -> object:
    """Restores integers in a table, a timestamp or the input schema."""
    if isinstance(value, Timed):
        return value.timed(clock)
    if isinstance(value, pd.Timestamp):
        return int(clock._decode(pd.DatetimeIndex([value]), False)[0])
    if isinstance(value, dict) and "freq" in value:
        return {**value, "freq": clock.step}
    if not isinstance(value, pd.DataFrame):
        return value
    result = value.copy()
    for name in value.select_dtypes(include="datetime").columns:
        result[name] = clock._decode(value[name], name not in _GRID)
    return result


def _message(clock: StepIndex, text: str) -> str:
    """Replaces timestamps in an error with the labels the caller knows."""

    def label(match):
        stamp = pd.DatetimeIndex([match.group()])
        return str(clock._decode(stamp, True)[0])

    return _STAMP.sub(label, text).replace(
        f"freq={clock.freq}", f"freq={clock.step}"
    )


def _run(clock: StepIndex, method, target, given: dict, options: dict):
    """Calls a method on timestamps and reports errors in integer steps."""
    try:
        for name in (*_TABLES, "cutoffs", "as_of"):
            if name in given:
                given[name] = _encoded(clock, name, given[name])
        return method(target, **given, **options)
    except ValueError as error:
        raise ValueError(_message(clock, str(error))) from error


class Timed:
    """A frozen result that can return integer steps instead of dates."""

    _clock: StepIndex | None

    def timed(self, clock: StepIndex) -> "Timed":
        """Converts the public tables and every later method call."""
        tables = {
            field.name: _decoded(clock, getattr(self, field.name))
            for field in dataclasses.fields(self)
            if not field.name.startswith("_")
        }
        return dataclasses.replace(self, _clock=clock, **tables)


def _wrap_timed(method: abc.Callable) -> abc.Callable:
    """Converts arguments and results of a method on a fitted result."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        clock = self._clock
        if clock is None:
            return method(self, *args, **kwargs)
        given = signature.bind(self, *args, **kwargs).arguments
        inner = dataclasses.replace(given.pop("self"), _clock=None)
        return _decoded(clock, _run(clock, method, inner, given, {}))

    return call


def timed(cls: _Class) -> _Class:
    """Adds integer time steps to the public methods of a fitted result."""
    for name in dir(cls):
        value = inspect.getattr_static(cls, name)
        if name[0] != "_" and inspect.isfunction(value):
            if name not in (*_UNCHANGED, "timed"):
                setattr(cls, name, _wrap_timed(value))
    return cls


def _wrap(method: abc.Callable) -> abc.Callable:
    """Converts arguments and results of one public method."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        config = self._config
        if config.start is None:
            return method(self, *args, **kwargs)
        given = signature.bind(self, *args, **kwargs).arguments
        options = given.pop("options", {})
        given.pop("self")
        for name in _TABLES:
            if given.get(name) is not None:
                given[name] = read_data(given[name])
        anchor = given["data"] if method.__name__ in _ANCHORS else None
        clock = _clock(config, anchor)
        inner = copy.copy(self)
        inner._config = dataclasses.replace(config, start=None)
        result = _run(clock, method, inner, given, options)
        if not isinstance(result, type(self)):
            return _decoded(clock, result)
        target = self if result is inner else result
        # Training may have measured the scales of the metric.
        target._config = dataclasses.replace(result._config, start=clock.start)
        target._fit = result._fit
        return target

    return call


def supported(cls: _Class) -> _Class:
    """Adds integer time steps to the public methods of a predictor."""
    for name in dir(cls):
        value = inspect.getattr_static(cls, name)
        if name.startswith("_") or name in _UNCHANGED:
            continue
        if isinstance(value, property):
            setattr(cls, name, property(_wrap(value.fget), doc=value.__doc__))
        elif inspect.isfunction(value):
            setattr(cls, name, _wrap(value))
    return cls


def check(config, source: pd.DataFrame) -> None:
    """Validates training rows before a predictor is returned."""
    if config.start is not None:
        source = _clock(config, source).encode(source)
    config.normalize(_ended.split(config, source)[0])
