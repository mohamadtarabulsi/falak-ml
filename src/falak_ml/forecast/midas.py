# SPDX-License-Identifier: SUL-1.0
"""Reversible mixed-frequency stacking for aligned series and samples."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _midas_calendar
from falak_ml.forecast.components import Components

_SLOT = "::midas:"


def _labels(keys, ratio):
    """Keeps each slot contiguous in chronological order."""
    return tuple(
        f"{key}{_SLOT}{slot}" for slot in range(1, ratio + 1) for key in keys
    )


def _unpack(labels, ratio):
    """Recovers ID order from slot one even for sorted forecast output."""
    suffix = f"{_SLOT}1"
    keys = tuple(
        key.removesuffix(suffix) for key in labels if key.endswith(suffix)
    )
    if not all(keys) or len(keys) * ratio != len(labels):
        raise ValueError("Expected a complete set of MIDAS component labels")
    expected = _labels(keys, ratio)
    order = pd.Index(labels).get_indexer(expected)
    if (order < 0).any():
        raise ValueError("Missing or mismatched MIDAS component labels")
    return keys, order


def _stack_static(table, labels):
    """Repeats fixed attributes for each slot."""
    if table is None:
        return None
    rows = np.arange(len(labels)) % len(table)
    stacked = table.iloc[rows].copy()
    stacked.index = pd.Index(labels)
    return stacked


def _restore_static(table, order, keys):
    """Checks that all slot copies describe the same component."""
    if table is None:
        return None
    stacked = table.iloc[order].reset_index(drop=True)
    original = stacked.iloc[: len(keys)].copy()
    rows = np.arange(len(order)) % len(keys)
    if not original.iloc[rows].reset_index(drop=True).equals(stacked):
        raise ValueError("Inconsistent static attributes across MIDAS slots")
    original.index = pd.Index(keys)
    return original


@dataclasses.dataclass(frozen=True)
class MIDAS:
    """Stacks higher-frequency values as separate low-frequency components.

    Every low-frequency period has a fixed number of high-frequency slots.
    All dates label period starts. The transformer learns no parameters and
    can invert forecasts on a new low-frequency grid.

    Attributes:
        low_freq: Output frequency, e.g. "QS", "W-MON" or "D".
        high_freq: Input frequency, e.g. "MS", "D" or "h" respectively.
        partial: Reject incomplete periods ("raise"), remove incomplete
            boundary periods ("trim") or keep only full periods ("drop").
        timezone: IANA zone for calendar boundaries. Input and output
            Components always use UTC timestamps.
    """

    low_freq: str
    _: dataclasses.KW_ONLY
    high_freq: str
    partial: str = "raise"
    timezone: str = "UTC"
    _calendar: _midas_calendar.Calendar = dataclasses.field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.partial, str) or self.partial not in (
            "raise",
            "trim",
            "drop",
        ):
            raise ValueError("partial must be 'raise', 'trim' or 'drop'")
        calendar = _midas_calendar.Calendar.create(
            self.low_freq, self.high_freq, self.timezone
        )
        object.__setattr__(self, "_calendar", calendar)

    @property
    def ratio(self) -> int:
        """Returns the exact count of high-frequency slots per period."""
        return self._calendar.ratio

    def transform(self, series: Components) -> Components:
        """Stacks values and publication times in slot-major component order.

        Each slot retains its own release time when supplied. An omitted
        release grid stays omitted, so conversion to a panel uses the end of
        each low-frequency period. No observations are imputed.
        """
        if not isinstance(series, Components):
            raise TypeError("Expected a Components series")
        dates, indices = self._calendar.groups(series.dates, self.partial)
        labels = _labels(series.components, self.ratio)
        shape = (len(dates), len(labels))
        values = series.to_array()[indices].reshape(*shape, series.shape[2])
        releases = series.available_at
        if releases is not None:
            releases = releases.to_numpy()[indices].reshape(shape)
        return Components(
            values,
            dates=dates,
            components=labels,
            available_at=releases,
            static=_stack_static(series.static, labels),
        )

    def inverse_transform(self, series: Components) -> Components:
        """Rebuilds the higher-frequency series from complete slot groups.

        Accepts observed periods or forecasts labeled by the same calendar
        and slot names. The component order follows the first slot. Supplied
        release times must not precede their reconstructed high-frequency
        timestamps.
        """
        if not isinstance(series, Components):
            raise TypeError("Expected a Components series")
        keys, order = _unpack(series.components, self.ratio)
        dates = self._calendar.expand(series.dates)
        shape = (len(dates), len(keys))
        values = series.to_array()[:, order].reshape(*shape, series.shape[2])
        releases = series.available_at
        if releases is not None:
            releases = releases.to_numpy()[:, order].reshape(shape)
        return Components(
            values,
            dates=dates,
            components=keys,
            available_at=releases,
            static=_restore_static(series.static, order, keys),
        )
