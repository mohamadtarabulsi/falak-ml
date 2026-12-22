# SPDX-License-Identifier: SUL-1.0
"""Selects target-date inputs available at each direct forecast lead."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _input_cells
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _validation
from falak_ml.forecast.panel import (
    _column,
    _normalize,
    _timestamps,
    planned,
)

Selection = abc.Mapping[int, abc.Sequence[str]]
Plan = tuple[tuple[int, tuple[str, ...]], ...]


def _described(leads: abc.Sequence[int]) -> str:
    """Lists fitted leads, or only the ends of an unbroken range."""
    if isinstance(leads, range) and leads.step == 1 and len(leads) > 1:
        return f"{leads[0]} to {leads[-1]}"
    return ", ".join(map(str, leads))


def _check_names(lead: int, names, known: tuple[str, ...]) -> None:
    """Requires distinct known columns, given as a sequence."""
    entry = f"known_by_horizon[{lead}]"
    if isinstance(names, (str, bytes)) or not isinstance(names, abc.Sequence):
        raise TypeError(f"{entry} must be a list of column names")
    for name in names:
        if not isinstance(name, str) or name not in known:
            raise ValueError(f"{entry} names {name!r}, which is not in known")
    if len(names) != len(set(names)):
        raise ValueError(f"{entry} repeats a column")


def normalize(
    selection: Selection | None,
    known: tuple[str, ...],
    leads: abc.Sequence[int],
    strategy: str,
) -> Plan:
    """Freezes a mapping of fitted leads to subsets of known columns."""
    if selection is None:
        return ()
    if not isinstance(selection, abc.Mapping):
        raise TypeError("known_by_horizon must map leads to column names")
    if selection and not known:
        raise ValueError(
            "known_by_horizon chooses among known inputs. Name the inputs in "
            "known"
        )
    if selection and strategy not in ("direct", "stacked"):
        raise ValueError(
            "known_by_horizon needs a direct or stacked model. A recursive "
            "model uses the same inputs for every lead"
        )
    result = []
    allowed = leads if isinstance(leads, range) else set(leads)
    for key, names in selection.items():
        lead = _validation.positive(key, "lead")
        if lead not in allowed:
            raise ValueError(
                f"Unfitted lead in known_by_horizon: {lead}. The model "
                f"forecasts leads {_described(leads)}"
            )
        _check_names(lead, names, known)
        result.append((lead, tuple(names)))
    return tuple(sorted(result))


@dataclasses.dataclass(frozen=True)
class Mask:
    """Identifies excluded feature positions and the need for a release."""

    excluded: tuple[int, ...]
    needs_release: bool


def masks(known: tuple[str, ...], plan: Plan) -> dict[int, Mask]:
    """Indexes each selection by its original feature positions."""
    return {
        lead: Mask(
            tuple(i for i, name in enumerate(known) if name not in names),
            bool(names),
        )
        for lead, names in plan
    }


def _planned(
    source: pd.DataFrame, frame: pd.DataFrame, name: str, selected: pd.Series
) -> pd.Series:
    """Reads the cells that a plan uses and locates the empty ones."""
    cells, keys = source.loc[selected, name], frame[selected]
    blank = cells.isna()
    if blank.any():
        raise ValueError(
            f"{name} is empty for {_row_errors.rows(keys[blank])}. Supply a "
            "value or leave the column out of this lead with known_by_horizon"
        )
    return _column(cells, keys)


def future(
    source: pd.DataFrame,
    expected: pd.DataFrame,
    known: tuple[str, ...],
    plan: Plan,
    leads: abc.Sequence[int],
) -> pd.DataFrame:
    """Parses only selected features, including for sparse or shuffled grids."""
    source = _input_cells.derive(source, known)
    frame = _normalize(source.assign(y=0.0), ())
    choices = dict(plan)
    required = {
        date: choices.get(lead, known)
        for date, lead in zip(expected["ds"].unique(), leads, strict=True)
    }
    for name in known:
        dates = [date for date, names in required.items() if name in names]
        if not dates:
            frame[name] = 0.0
            continue
        if name not in source:
            raise ValueError(f"Missing future column: {name}")
        values = _planned(source, frame, name, frame["ds"].isin(dates))
        frame[name] = values.reindex(frame.index, fill_value=0.0)
    dates = [date for date, names in required.items() if names]
    if dates:
        source = planned(source)
        selected = frame["ds"].isin(dates)
        releases = _column(
            source.loc[selected, "known_at"], frame[selected], _timestamps
        )
        frame["known_at"] = releases.reindex(
            frame.index, fill_value=pd.Timestamp.min
        )
    else:
        frame["known_at"] = pd.Timestamp.min
    return frame
