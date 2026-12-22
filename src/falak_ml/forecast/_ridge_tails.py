# SPDX-License-Identifier: SUL-1.0
"""Aligns unequal live endpoints to an explicit shared publication date."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import panel

# Preserve Panel.window's release filtering and covariate validation.
# pylint: disable=protected-access


def steps(start: pd.Timestamp, end: pd.Timestamp, freq: str) -> int:
    """Counts calendar periods without expanding unbounded tick ranges."""
    offset = _frequencies.rule(freq)
    if isinstance(offset, _frequencies.FIXED):
        count, remainder = divmod(end.value - start.value, offset.nanos)
        if remainder:
            raise ValueError("as_of must align with each series calendar")
        if count > 1_000_000:
            raise ValueError("Bridge exceeds one million periods")
        return count
    dates = pd.date_range(start, end, freq=offset)
    if dates[-1] != end:
        raise ValueError("as_of must align with each series calendar")
    return len(dates) - 1


def gap(local: panel.Panel, origin: pd.Timestamp) -> int:
    """Counts both missing periods and trailing withheld observations."""
    if local.next_date > origin:
        raise ValueError("Each observed series must end before as_of")
    rows = local._rows
    late = rows.loc[rows["available_at"] >= origin, "ds"]
    stop = local.next_date if late.empty else late.min()
    if stop <= local.dates[0]:
        raise ValueError("No published history before as_of for a series")
    return steps(stop, origin, local.freq)


def extend(local: panel.Panel, origin: pd.Timestamp) -> panel.Panel:
    """Marks the unobserved tail as unreleased without inventing labels."""
    if local.next_date == origin:
        return local
    missing = steps(local.next_date, origin, local.freq)
    dates = panel._calendar(
        local.dates[0], len(local.dates) + missing, local.freq
    )
    rows = local._rows.copy()
    first = rows.ds == local.next_date
    if first.any():
        rows.loc[first, "available_at"] = origin
    else:
        if local.known:
            raise ValueError(
                "Missing known covariates through forecast horizon"
            )
        barrier = rows.tail(1).assign(
            ds=local.next_date, available_at=origin, y=float("nan")
        )
        rows = pd.concat([rows, barrier], ignore_index=True)
    return dataclasses.replace(local, dates=dates, next_date=origin, _rows=rows)
