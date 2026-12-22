# SPDX-License-Identifier: SUL-1.0
"""Reversible integer clocks for pandas panels and component matrices."""

from collections import abc
import dataclasses
import functools
import numbers
import re
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast.data import DataSource, read_data

_Function = TypeVar("_Function", bound=abc.Callable)
_TICK_LIMIT = 2**63
_GRID = ("ds", "origin", "train_end")
_RELEASES = ("available_at", "known_at", "static_at")
_SPAN = re.compile(r'"?\b(\d+)ns\b"?')
# Errors write midnight, the clock of the first label, as a bare date.
_STAMP = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?|\b1970-01-01\b")


def _integer(value, name):
    """Checks bounds before signed arithmetic, including unsigned input."""
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value):
        value = int(value)
    if (
        isinstance(value, (bool, np.timedelta64))
        or not isinstance(value, numbers.Integral)
        or not -_TICK_LIMIT <= int(value) < _TICK_LIMIT
    ):
        raise ValueError(f"{name} requires signed 64-bit integer labels")
    return int(value)


def _offsets(values):
    """Reads exact nanoseconds without treating raw integers as dates."""
    if not pd.api.types.is_datetime64_any_dtype(values.dtype):
        raise ValueError("Expected encoded datetime labels")
    try:
        dates = pd.DatetimeIndex(values).as_unit("ns")
    except (OverflowError, ValueError) as exc:
        raise ValueError("Dates exceed nanosecond range") from exc
    return dates.asi8


@dataclasses.dataclass(frozen=True)
class StepIndex:
    """Maps integer steps to a synthetic clock, including publication times.

    One integer tick is one nanosecond and the anchor is the Unix epoch. Keep
    this object with your model to convert later inputs and outputs. Clock
    values have no real calendar interpretation.

    Attributes:
        start: Integer label at the epoch. Choose one near the observed range.
        step: Positive distance between observations in the same series.
    """

    start: int = 0
    step: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _integer(self.start, "start"))
        object.__setattr__(self, "step", _integer(self.step, "step"))
        if self.step <= 0:
            raise ValueError("step must be positive")
        try:
            ticks = _frequencies.rule(self.freq).nanos
        except (OverflowError, ValueError) as exc:
            raise ValueError("step exceeds pandas frequency range") from exc
        # pandas 2 reads the number in a frequency as a float. Allow the same
        # steps with pandas 3, so that both open the same models.
        if ticks != self.step or int(float(self.step)) != self.step:
            raise ValueError("step exceeds exact pandas frequency range")

    @property
    def freq(self) -> str:
        """Returns the frequency string to use with the encoded data."""
        return f"{self.step}ns"

    def _distance(self, value, release):
        """Computes one offset in Python integers to prevent wraparound."""
        if pd.api.types.is_scalar(value) and pd.isna(value):
            if release:
                return pd.NaT.value
            raise ValueError("Missing step label")
        offset = _integer(value, "Time") - self.start
        if not -_TICK_LIMIT < offset < _TICK_LIMIT:
            raise ValueError("Offset exceeds nanosecond range; move start")
        if not release and offset % self.step:
            raise ValueError("Label is off the step grid")
        return offset

    def stamp(self, label: int) -> pd.Timestamp:
        """Encodes an observation or forecast origin on the step grid."""
        return pd.Timestamp(self._distance(label, False), unit="ns")

    def _encode(self, values: abc.Collection, release: bool) -> np.ndarray:
        """Encodes arrays without inferring a float dtype for labels."""
        dtype = getattr(values, "dtype", None)
        if isinstance(dtype, np.dtype) and dtype.kind in "iu":
            # Series share their dates, so each label is converted once.
            labels, codes = np.unique(np.asarray(values), return_inverse=True)
            return self._encode(labels.tolist(), release)[codes]
        offsets = np.fromiter(
            (self._distance(item, release) for item in values),
            dtype=np.int64,
            count=len(values),
        )
        return offsets.view("datetime64[ns]")

    def _decode(self, values, release):
        """Restores integer labels and checks endpoints before arithmetic."""
        offsets = _offsets(values)
        missing = offsets == pd.NaT.value
        valid = offsets[~missing]
        if not release:
            if missing.any():
                raise ValueError("Missing step label")
            if (valid % self.step).any():
                raise ValueError("Timestamp is off the step grid")
        if len(valid) and (
            self.start + int(valid.max()) >= _TICK_LIMIT
            or self.start + int(valid.min()) < -_TICK_LIMIT
        ):
            raise ValueError("Decoded labels exceed signed 64-bit range")
        if not missing.any():
            return offsets + self.start
        labels = np.zeros_like(offsets)
        labels[~missing] = valid + self.start
        return pd.arrays.IntegerArray(labels, missing)

    @staticmethod
    def _convert(frame, layout, convert):
        """Converts by position so duplicate row labels retain their order."""
        if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
            raise ValueError("Expected a DataFrame with unique columns")
        result = frame.copy()
        if layout == "panel":
            if frame.columns.nlevels != 1 or "ds" not in frame:
                raise ValueError("Expected a panel with a ds column")
            for name in (*_GRID, *_RELEASES):
                if name in frame:
                    result[name] = convert(frame[name], name in _RELEASES)
        elif layout in ("wide", "releases"):
            result.index = pd.Index(
                convert(frame.index, False), name=frame.index.name
            )
            if layout == "releases":
                for name in frame:
                    result[name] = convert(frame[name], True)
        else:
            raise ValueError("layout must be panel, wide or releases")
        return result

    def encode(
        self, frame: pd.DataFrame, *, layout: str = "panel"
    ) -> pd.DataFrame:
        """Returns a copy with integer labels replaced by exact timestamps.

        Args:
            frame: Input data with signed integer labels or decimal strings.
            layout: Use "panel" for ds, origin, train_end, available_at,
                known_at and static_at columns. Use "wide" to convert only
                the index, or "releases" for both the index and every cell.

        Returns:
            Data with a synthetic UTC clock. Missing release times remain
            missing. Use the forecasting API to check data completeness.
        """
        return self._convert(frame, layout, self._encode)

    def decode(
        self, frame: pd.DataFrame, *, layout: str = "panel"
    ) -> pd.DataFrame:
        """Reverses encode, including new forecast dates on the same grid.

        Args:
            frame: Input data with pandas datetime axes or columns.
            layout: Same choices as encode.

        Returns:
            A copy with integer labels. Horizon and row counts remain in
            observation units regardless of step.
        """
        return self._convert(frame, layout, self._decode)


def _is_step(freq: object) -> bool:
    """Tells a distance in whole steps from a pandas frequency."""
    return isinstance(freq, (int, np.integer)) and not isinstance(freq, bool)


def _anchored(clock: StepIndex, data: pd.DataFrame) -> StepIndex:
    """Moves the grid onto the first label of a table, if it has one."""
    if "ds" not in data or data.empty:
        return clock
    # Reading the label through an index also checks its type.
    first = StepIndex().stamp(data["ds"].iloc[0]).value
    return StepIndex(first % clock.step, clock.step)


def _message(clock: StepIndex, text: str) -> str:
    """Replaces timestamps in an error with the labels the caller knows."""

    def label(match: re.Match[str]) -> str:
        stamp = pd.DatetimeIndex([match.group()])
        # pylint: disable-next=protected-access
        return str(clock._decode(stamp, True)[0])

    return _SPAN.sub(r"\1", _STAMP.sub(label, text))


def _accept_steps(function: _Function) -> _Function:
    """Lets a function of dated tables take a whole number as its freq."""

    @functools.wraps(function)
    def call(data: DataSource, **options: Any) -> pd.DataFrame:
        if not _is_step(options.get("freq")):
            return function(data, **options)
        data = read_data(data)
        clock = _anchored(StepIndex(step=int(options["freq"])), data)
        options["freq"] = clock.freq
        try:
            if options.get("origin") is not None:
                options["origin"] = clock.stamp(options["origin"])
            table = function(clock.encode(data), **options)
        except ValueError as error:
            raise ValueError(_message(clock, str(error))) from error
        return clock.decode(table)

    return call
