# SPDX-License-Identifier: SUL-1.0
"""Selects target-date inputs available at each direct forecast lead."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast.panel import _column, _normalize, _timestamps

Selection = abc.Mapping[int, abc.Sequence[str]]
Plan = tuple[tuple[int, tuple[str, ...]], ...]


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
    if selection and (not known or strategy not in ("direct", "stacked")):
        raise ValueError("Use known with a direct or stacked model")
    result = []
    allowed = leads if isinstance(leads, range) else set(leads)
    for key, names in selection.items():
        lead = _validation.positive(key, "lead")
        if lead not in allowed:
            raise ValueError(f"Unfitted lead in known_by_horizon: {lead}")
        if isinstance(names, (str, bytes)) or not isinstance(
            names, abc.Sequence
        ):
            raise TypeError("Expected a sequence of known column names")
        if any(
            not isinstance(name, str) or name not in known for name in names
        ) or len(names) != len(set(names)):
            raise ValueError("Expected a distinct subset of known columns")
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


def future(
    source: pd.DataFrame,
    expected: pd.DataFrame,
    known: tuple[str, ...],
    plan: Plan,
    leads: abc.Sequence[int],
) -> pd.DataFrame:
    """Parses only selected features, including for sparse or shuffled grids."""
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
        selected = frame["ds"].isin(dates)
        values = _column(source.loc[selected, name], frame[selected])
        frame[name] = values.reindex(frame.index, fill_value=0.0)
    dates = [date for date, names in required.items() if names]
    if dates:
        if "known_at" not in source:
            raise ValueError("Missing future column: known_at")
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
