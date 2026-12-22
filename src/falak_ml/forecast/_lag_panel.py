# SPDX-License-Identifier: SUL-1.0
"""Line up histories that start or end on different dates."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import (
    _calendar_errors,
    columnar_spec,
    lag_plan,
    panel,
)
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.panel import (
    _RESERVED,
    _calendar,
    _normalize,
    _series_ids,
    _timestamps,
)


def staggered(batch: panel.Panel) -> bool:
    """Tells whether some series start after the first date of the panel."""
    start = batch._common_start  # pylint: disable=protected-access
    return start is not None and start > batch.dates[0]


def _uneven(data: pd.DataFrame, freq: str) -> panel.Panel | None:
    """Reads series with different ends at once.

    Returns None if no series has some date between the first and the last,
    and for input that prepare refuses.
    """
    if not {"unique_id", "ds", "y"}.issubset(data) or data["y"].isna().any():
        return None
    frame = _normalize(data, ())
    days = pd.DatetimeIndex(frame["ds"].unique()).sort_values()
    calendar = _calendar(days[0], len(days) + 1, freq)
    if not days.equals(calendar[:-1]):
        return None
    tick = calendar.searchsorted(frame["ds"])
    if "available_at" in data:
        frame["available_at"] = _timestamps(data["available_at"])
    else:
        frame["available_at"] = calendar[tick + 1] - pd.Timedelta(1, "ns")
    frame = frame.sort_values(["unique_id", "ds"], ignore_index=True)
    tick = calendar.searchsorted(frame["ds"])
    ids = frame["unique_id"].to_numpy()
    first = np.r_[True, ids[1:] != ids[:-1]]
    step = np.where(first[1:], 1, np.diff(tick))
    if (step > 1).any():
        row = np.argmax(step > 1)
        raise ValueError(
            f"Each series needs a dense calendar at {freq}. {ids[row]} has no "
            f"row at {calendar[tick[row] + 1]}. See forecast.inspect_gaps"
        )
    if (step < 1).any() or (frame["available_at"] < frame["ds"]).any():
        return None
    start = calendar[tick[first].max()]
    return panel.Panel(days, calendar[-1], freq, (), frame, _common_start=start)


def _by_last_date(data: pd.DataFrame, freq: str) -> list[panel.Panel]:
    """Prepares the series that share a last date together."""
    if not {"unique_id", "ds", "y"}.issubset(data):
        return []
    last = _timestamps(data["ds"]).groupby(_series_ids(data)).transform("max")
    if last.nunique() < 2:
        return []
    if data["y"].isna().any():
        # Different ends are fine here, so name the target that is not.
        raise _calendar_errors.blank(_normalize(data, ()))
    return [
        panel.prepare(data[last == date], freq=freq, allow_unequal_starts=True)
        for date in np.sort(last.unique())
    ]


def read(
    data: pd.DataFrame, freq: str, origin: pd.Timestamp | str | None
) -> tuple[list[tuple[panel.Panel, pd.DatetimeIndex]], bool]:
    """Prepares the panel and its dates through origin.

    A series that stopped early keeps its own next date. That is the first
    date after its last observation, for which its lags are still known.
    Series without a common calendar come back as several panels. The flag
    tells whether every series covers all dates.
    """
    data = data.reset_index(drop=True)
    even = False
    try:
        batches = [panel.prepare(data, freq=freq, allow_unequal_starts=True)]
        even = not staggered(batches[0])
    except ValueError:
        whole = _uneven(data, freq)
        batches = [whole] if whole else _by_last_date(data, freq)
        if not batches:
            raise
    dates = [
        batch.dates.append(pd.DatetimeIndex([batch.next_date]))
        for batch in batches
    ]
    if len(batches) == 1:
        return [(batches[0], columnar_spec.through(dates[0], origin))], even
    end = columnar_spec.through(
        pd.DatetimeIndex(np.unique(np.concatenate(dates))), origin
    )[-1]
    tables = [
        (batch, grid[grid <= end])
        for batch, grid in zip(batches, dates)
        if grid[0] <= end
    ]
    return tables, even


@dataclasses.dataclass(frozen=True)
class Block:
    """Histories moved to a common first column and padded at the end.

    Padding comes after the last row of a series, where a trailing
    statistic cannot reach it. The mask inside selects the real rows.
    """

    keys: pd.DataFrame
    values: np.ndarray
    release: np.ndarray | None
    inside: np.ndarray


def blocks(batch: panel.Panel, dates: pd.DatetimeIndex) -> abc.Iterator[Block]:
    """Yields series of similar length together, to bound the padding."""
    frame = batch.frame
    ids = frame["unique_id"].to_numpy()
    size = len(dates)
    first = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    series = np.repeat(np.arange(len(first)), np.diff(np.r_[first, len(frame)]))
    tick = dates.searchsorted(frame["ds"])
    start = tick[first]
    release = dates.searchsorted(frame["available_at"], side="right")
    last = tick[np.r_[first[1:], len(frame)] - 1]
    # Every series ends with a row for the date after its last value.
    lengths = np.minimum(last + 2, size) - start
    # Doubling lengths share a block, which at most doubles its memory.
    kinds = np.frexp(lengths)[1]
    for kind in np.unique(kinds[lengths > 0]):
        chosen = np.flatnonzero((kinds == kind) & (lengths > 0))
        place = np.full(len(first), -1)
        place[chosen] = np.arange(len(chosen))
        width = lengths[chosen].max()
        picked = np.flatnonzero((place[series] >= 0) & (tick < size - 1))
        cells = place[series[picked]], (tick - start[series])[picked]
        values = np.zeros((len(chosen), width))
        values[cells] = frame["y"].to_numpy()[picked]
        due = None
        if (release[picked] > tick[picked] + 1).any():
            due = np.zeros(values.shape, dtype=np.int64)
            due[cells] = release[picked] - start[series[picked]]
        inside = np.arange(width) < lengths[chosen][:, None]
        keys = pd.DataFrame(
            {
                "unique_id": np.repeat(ids[first[chosen]], lengths[chosen]),
                "ds": dates.to_numpy()[
                    (np.arange(width) + start[chosen][:, None])[inside]
                ],
            }
        )
        yield Block(keys, values, due, inside)


def request(
    transforms: lt.Requests, time_agg: str | None, pooled: bool
) -> lag_plan.Plan:
    """Checks the features asked for and how each date is reduced."""
    if time_agg is not None and (
        not isinstance(time_agg, str)
        or time_agg not in ("mean", "sum", "min", "max", "count")
    ):
        raise ValueError("time_agg must be mean, sum, min, max or count")
    pooled = pooled and time_agg is None
    plan = lag_plan.prepare(transforms, (), pooled=pooled)
    if not plan.outputs:
        raise ValueError("Expected a nonempty lag_transforms mapping")
    if pooled:
        if plan.points or any(spec.alpha is not None for spec in plan.windows):
            raise ValueError(
                "Use time_agg for pooled Lag or exponential smoothing"
            )
    return plan


def check_names(
    frame: pd.DataFrame, names: abc.Sequence[str], message: str
) -> None:
    """Requires distinct names of columns that the data has."""
    if (
        not isinstance(names, abc.Sequence)
        or isinstance(names, str)
        or not all(isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(message)
    absent = [name for name in names if name not in frame]
    if absent:
        raise ValueError(f"{message}. The data has no column {absent[0]!r}")


def _check_labels(values: pd.Series) -> None:
    """Requires a complete column of text, integers or true and false."""
    kind = pd.api.types.infer_dtype(values.astype(object))
    if values.isna().any() or kind not in {"string", "integer", "boolean"}:
        raise ValueError(
            f"{values.name} needs complete string, integer or true/false labels"
        )
    if kind == "string" and any(not key.strip() for key in values.unique()):
        raise ValueError(f"{values.name} needs nonempty labels")


def members(
    frame: pd.DataFrame, ids: np.ndarray, names: abc.Sequence[str]
) -> abc.Iterable[np.ndarray]:
    """Batch disjoint groups with the same number of member series."""
    message = "groupby requires distinct static column names"
    check_names(frame, names, message)
    if any(not name.strip() or name in _RESERVED for name in names):
        raise ValueError(message)
    if not names:
        return [np.arange(len(ids))[None, :]]
    labels = frame[list(names)].copy()
    for name in names:
        _check_labels(labels[name])
    labels["unique_id"] = _series_ids(frame)
    labels = labels.drop_duplicates().set_index("unique_id")
    if not labels.index.is_unique:
        key = labels.index[labels.index.duplicated()][0]
        raise ValueError(
            f"groupby labels must be static per series. {key} has several. "
            "Put labels that change over time in partition_by"
        )
    groups = labels.loc[ids].groupby(list(names), observed=True, sort=False)
    batches = {}
    for indices in groups.indices.values():
        batches.setdefault(len(indices), []).append(indices)
    return (np.stack(batch) for batch in batches.values())


def parents(
    frame: pd.DataFrame, ids: np.ndarray, names: abc.Sequence[str]
) -> np.ndarray:
    """Numbers the group of each series."""
    groups = np.empty(len(ids), dtype=int)
    index = 0
    for batch in members(frame, ids, names):
        for group in batch:
            groups[group] = index
            index += 1
    return groups
