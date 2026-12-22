# SPDX-License-Identifier: SUL-1.0
"""Turn questions about inputs into edited copies of a plan."""

from collections import abc
import dataclasses
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast._cleaning_work import day
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _series_ids, _timestamps

_ACTIONS = ("set", "add", "multiply")
Label = str | int | pd.Timestamp


@dataclasses.dataclass(frozen=True)
class Change:
    """One edit of an input that is known ahead, such as a price.

    Attributes:
        column: Input to change.
        set: New value. Give exactly one of set, add and multiply.
        add: Amount to add to the planned value, or to take off if negative.
        multiply: Factor for the planned value. 1.1 means 10% more.
        start: First date that changes. By default the first planned date.
        end: Last date that changes. By default the last planned date.
        series: One or more values of unique_id. By default all of them.
    """

    column: str
    set: float | None = None
    add: float | None = None
    multiply: float | None = None
    start: Label | None = None
    end: Label | None = None
    series: str | int | abc.Sequence[str | int] | None = None

    def __post_init__(self):
        given = [name for name in _ACTIONS if getattr(self, name) is not None]
        if len(given) != 1:
            raise ValueError(
                f"A change of {self.column!r} needs exactly one of set, add "
                "or multiply"
            )
        value = getattr(self, given[0])
        if not isinstance(value, numbers.Real) or not np.isfinite(value):
            raise ValueError(f"{given[0]} must be a number, not {value!r}")

    def __str__(self):
        words = {"set": "at", "add": "changed by", "multiply": "times"}
        action = next(n for n in _ACTIONS if getattr(self, n) is not None)
        text = f"{self.column} {words[action]} {getattr(self, action):g}"
        if self.start is not None:
            text += f" from {self.start}"
        if self.end is not None:
            text += f" until {self.end}"
        if self.series is not None:
            text += " for " + ", ".join(self._names())
        return text

    def _names(self) -> list[str]:
        """Returns the chosen series as text."""
        one = isinstance(self.series, (str, numbers.Integral))
        return [str(name) for name in ([self.series] if one else self.series)]

    def _rows(self, plan: pd.DataFrame) -> pd.Series:
        """Marks the planned rows to edit."""
        mask = pd.Series(True, plan.index)
        for name, side in (("start", "ge"), ("end", "le")):
            label = getattr(self, name)
            if label is not None:
                mask &= getattr(plan["ds"], side)(_label(label, plan["ds"]))
        if self.series is not None:
            unknown = set(self._names()).difference(plan["unique_id"])
            if unknown:
                raise ValueError(f"No plan for series {sorted(unknown)}")
            mask &= plan["unique_id"].isin(self._names())
        if not mask.any():
            first, last = day(plan["ds"].min()), day(plan["ds"].max())
            raise ValueError(
                f"{self} matches no planned date. The plan runs from {first} "
                f"to {last}"
            )
        return mask

    def apply(self, plan: pd.DataFrame) -> pd.DataFrame:
        """Returns a copy of the plan with this edit."""
        values = plan[self.column].copy()
        rows = self._rows(plan)
        if self.set is not None:
            values[rows] = float(self.set)
        elif self.add is not None:
            values[rows] += self.add
        else:
            values[rows] *= self.multiply
        return plan.assign(**{self.column: values})


def _label(value: Label, dates: pd.Series) -> Label:
    """Reads a date the same way as the dates of the plan."""
    if pd.api.types.is_integer_dtype(dates):
        return int(value)
    text = value if isinstance(value, str) else str(value)
    return _timestamps(pd.Series([text], name="ds")).iloc[0]


def read(future: DataSource, known: abc.Sequence[str]) -> pd.DataFrame:
    """Loads planned inputs as numbers, one row per series and date."""
    plan = read_data(future).reset_index(drop=True)
    missing = {"ds", *known}.difference(plan)
    if missing:
        raise ValueError(f"The plan lacks the columns {sorted(missing)}")
    whole = pd.api.types.is_integer_dtype(plan["ds"])
    return plan.assign(
        unique_id=_series_ids(plan),
        ds=plan["ds"] if whole else _timestamps(plan["ds"]),
        **{name: pd.to_numeric(plan[name]).astype(float) for name in known},
    )


def _change(value: Change | abc.Mapping) -> Change:
    """Accepts a change written as a mapping, as in a JSON file."""
    if isinstance(value, Change):
        return value
    if not isinstance(value, abc.Mapping):
        raise ValueError(f"Expected a forecast.Change, not {value!r}")
    names = [field.name for field in dataclasses.fields(Change)]
    unknown = set(value).difference(names)
    if unknown or "column" not in value:
        raise ValueError(f"A change has the fields {names}, not {list(value)}")
    return Change(**value)


def scenarios(changes) -> dict[str, list[Change]]:
    """Names every scenario and lists its edits.

    Args:
        changes: One change, a list of changes that happen together, or a
            mapping from names of scenarios to either of them.
    """
    if isinstance(changes, abc.Mapping) and "column" not in changes:
        named = dict(changes)
    else:
        named = {None: changes}
    result = {}
    for name, value in named.items():
        together = isinstance(value, abc.Sequence) and not isinstance(
            value, str
        )
        edits = [_change(item) for item in (value if together else [value])]
        if not edits:
            raise ValueError(f"Scenario {name!r} lists no change")
        result[name or " and ".join(map(str, edits))] = edits
    if not result:
        raise ValueError("Expected at least one change")
    return result


def edit(
    plan: pd.DataFrame, name: str, changes: list[Change], known: tuple[str, ...]
) -> pd.DataFrame:
    """Applies the edits of one scenario in order."""
    result = plan
    for change in changes:
        if change.column not in known:
            raise ValueError(
                f"{change.column!r} cannot be changed. This predictor knows "
                f"only {list(known)} ahead of time"
            )
        result = change.apply(result)
    if result[list(known)].equals(plan[list(known)]):
        raise ValueError(
            f"Scenario {name!r} changes nothing, since the plan already has "
            "these values"
        )
    return result
