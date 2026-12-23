# SPDX-License-Identifier: SUL-1.0
"""Reads events and items from tables with columns of any name."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text
from falak_ml.forecast import data as sources
from falak_ml.recommend import _leaks
from falak_ml.recommend import _log
from falak_ml.recommend import _worth

ROLES = ("customer", "item", "time", "action", "quantity", "rating")
_ALIASES = {
    "customer": (
        "customer user client member visitor account shopper buyer reader "
        "viewer listener person guest student subscriber player session"
    ),
    "item": (
        "item product sku article stock asin parentasin movie film song "
        "track artist album video book isbn post content game listing course "
        "recipe restaurant hotel show app itemdescription"
    ),
    "time": (
        "time timestamp date datetime when ts ds day eventtime eventdate "
        "orderdate ordertime purchasedate invoicedate createdat"
    ),
    "action": (
        "action event eventtype eventname actiontype behavior behaviour "
        "interaction activity type"
    ),
    "quantity": "quantity qty units plays",
    "rating": "rating stars",
}
# Only people and things have a name of their own.
_ENDINGS = {
    role: ("", "id", "code", "number", "no", "key", "name")
    for role in ("customer", "item")
}


def _find(names: abc.Iterable, role: str) -> str | None:
    """Picks the column whose name fits a role best."""
    known, found = _ALIASES[role].split(), {}
    for name in names:
        word = _worth.plain(name)
        for rank, ending in enumerate(_ENDINGS.get(role, ("",))):
            stem = word.removesuffix(ending)
            if word.endswith(ending) and stem in known:
                found[known.index(stem), rank] = name
    return found[min(found)] if found else None


def _named(frame: pd.DataFrame, chosen: abc.Mapping) -> dict[str, str]:
    """Checks the columns that the user named."""
    columns = {role: name for role, name in chosen.items() if name}
    missing = [name for name in columns.values() if name not in frame]
    if missing:
        raise ValueError(
            f"Missing columns: {missing}. The table has {list(frame.columns)}"
        )
    return columns


def _only_date(frame: pd.DataFrame, free: list[str]) -> str | None:
    """Finds the one column that holds dates, whatever its name."""
    # pylint: disable-next=protected-access
    dates = [name for name in free if _column_roles._is_date(frame[name])]
    return dates[0] if len(dates) == 1 else None


def find_columns(frame: pd.DataFrame, chosen: abc.Mapping) -> dict[str, str]:
    """Finds the column of each role, keeping the user's choices."""
    columns = _named(frame, chosen)
    free = [name for name in frame.columns if name not in columns.values()]
    for role in ROLES:
        if role not in columns and (name := _find(free, role)) is not None:
            columns[role] = name
            free.remove(name)
    if "time" not in columns and (name := _only_date(frame, free)):
        columns["time"] = name
    for role in ("customer", "item", "time"):
        if role not in columns:
            raise ValueError(
                f"Can't tell which column holds the {role}. Pass {role}= with "
                f"one of {list(frame.columns)}"
            )
    return columns


def customer_column(frame: pd.DataFrame) -> str:
    """Finds the column with the customers, without the other roles."""
    if (name := _find(list(frame.columns), "customer")) is None:
        raise ValueError(
            "Can't tell which column holds the customers. Pass a table with "
            f"that column alone, instead of {list(frame.columns)}"
        )
    return name


def _labels(values: pd.Series) -> pd.Series:
    """Removes outer spaces and the .0 that a gap adds to whole numbers."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype(values.cat.categories.dtype)
    if pd.api.types.is_float_dtype(values):
        whole = values.dropna().mod(1).eq(0).all()
        return values.astype("Int64").astype(object) if whole else values
    if pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(
        values
    ):
        text = values.map(lambda v: v.strip() if isinstance(v, str) else v)
        return text.astype(object).where(text.notna() & (text != ""), None)
    return values


def _codes(values: pd.Series) -> tuple[np.ndarray, pd.Index]:
    codes, names = pd.factorize(values, sort=False)
    return codes.astype(np.int32), pd.Index(names)


def _bought(frame: pd.DataFrame, name: str, notes: list[str]):
    """Counts large quantities for more, and marks rows above zero."""
    amount = _messy_text.numbers(frame[name])[0].fillna(1).to_numpy()
    keep = amount > 0
    if not keep.all():
        notes.append(
            f"Left out {(~keep).sum():,} rows where {name} is zero or less"
        )
    return np.log2(1 + np.where(keep, amount, 0)), keep


def _liked(frame: pd.DataFrame, name: str, notes: list[str]) -> np.ndarray:
    """Marks ratings in the upper half of the scale, and missing ones."""
    rating = _messy_text.numbers(frame[name])[0]
    middle = (rating.min() + rating.max()) / 2
    if rating.nunique() < 2:
        return np.ones(len(frame))
    notes.append(
        f"A {name} above {middle:g} counts as liked, the rest only as seen"
    )
    return (rating.isna() | (rating > middle)).to_numpy(dtype=float)


def _cleaned(
    frame: pd.DataFrame, columns: abc.Mapping[str, str], notes: list[str]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Leaves out unusable rows and says how much each other row counts."""
    frame = frame[list(columns.values())].reset_index(drop=True)
    needed = [columns[role] for role in ("customer", "item", "time")]
    for name in needed[:2]:
        frame[name] = _labels(frame[name])
    keep = frame[needed].notna().all(axis=1).to_numpy(copy=True)
    listed = f"{needed[0]}, {needed[1]} or {needed[2]}"
    if not keep.all():
        notes.append(f"Left out {(~keep).sum():,} rows without a {listed}")
    factor = np.ones(len(frame))
    if name := columns.get("quantity"):
        factor, positive = _bought(frame, name, notes)
        keep &= positive
    if name := columns.get("rating"):
        factor *= _liked(frame, name, notes)
    if not keep.any():
        raise ValueError(f"No row has a {listed}")
    return frame[keep], factor[keep]


def read(
    data: sources.DataSource,
    chosen: abc.Mapping[str, str | None],
    weights: abc.Mapping[str, float] | None = None,
    goal: str | abc.Sequence[str] | None = None,
) -> tuple[_log.Log, dict[str, str], list[str]]:
    """Loads events and sorts them by time.

    Args:
        data: Table or file with one row per event.
        chosen: Column names given by the user, by role.
        weights: What each action is worth.
        goal: Action or actions that a recommendation should bring about. By
            default the one worth most that occurs at least 100 times.

    Returns:
        The events, the column read for each role, and notes on what was
        changed or assumed.
    """
    frame, notes = sources.read_data(data), []
    if frame.empty:
        raise ValueError("The table has no rows")
    columns = find_columns(frame, chosen)
    frame, factor = _cleaned(frame, columns, notes)
    days, dated = _log.to_days(frame[columns["time"]])
    # Positions follow time, so the order of the rows can't break ties.
    order = np.argsort(days, kind="stable")
    frame, factor, days = frame.iloc[order], factor[order], days[order]
    action, actions, worth, aims = _actions(
        frame, columns.get("action"), weights, goal, notes
    )
    customer, customers = _codes(frame[columns["customer"]])
    item, items = _codes(frame[columns["item"]])
    log = _log.Log(
        customer=customer,
        item=item,
        time=days,
        action=action,
        value=(worth[action] * factor).astype(np.float32),
        fine=factor > 0,
        customers=customers,
        items=items,
        actions=actions,
        worth=worth,
        aims=aims,
        dated=dated,
    )
    return log, columns, notes


def _actions(frame, name, weights, goal, notes):
    """Returns the action per event, all names, their worth and the aims."""
    if name is None:
        if weights or goal:
            raise ValueError("weights and goal need a column of actions")
        nothing = np.zeros(len(frame), dtype=np.int32)
        return nothing, ("chosen",), np.ones(1), np.ones(1, dtype=bool)
    action, actions = _codes(_labels(frame[name]).fillna("unknown"))
    actions = tuple(map(str, actions))
    worth, guessed = _worth.values(actions, weights)
    if guessed:
        notes.append("Counted " + ", ".join(guessed) + " with a weight of 1")
    return action, actions, worth, _worth.goals(actions, action, worth, goal)


def add_items(
    log: _log.Log, data: sources.DataSource, column: str
) -> tuple[_log.Log, pd.DataFrame]:
    """Reads what is known about each item.

    Args:
        log: Events that name items.
        data: Table or file with one row per item.
        column: Name of the item column in the events.

    Returns:
        The events with items that nobody has chosen yet added at the end,
        and a table with one row per item in the same order.
    """
    frame = sources.read_data(data)
    name = column if column in frame else _find(frame.columns, "item")
    if name is None:
        raise ValueError(
            f"The item table needs the column {column!r}. It has "
            f"{list(frame.columns)}"
        )
    labels = _labels(frame[name])
    first = (labels.notna() & ~labels.duplicated()).to_numpy()
    frame, names = frame[first], pd.Index(labels[first])
    place = _log.find(log.items, names)
    if (place < 0).all():
        # One of the two tables may hold numbers as text.
        place = _log.find(log.items.map(str), names)
    new = place < 0
    if new.all():
        raise ValueError(
            f"No {name} of the item table occurs in the events. The events "
            f"have items such as {log.items.tolist()[0]!r}, the table "
            f"{names.tolist()[0]!r}"
        )
    place[new] = len(log.items) + np.arange(new.sum())
    items = log.items.append(names[new]) if new.any() else log.items
    about = frame.drop(columns=name).set_axis(place)
    about = about.reindex(range(len(items)))
    return dataclasses.replace(log, items=items), about


def load(
    events: sources.DataSource,
    items: sources.DataSource | None,
    chosen: abc.Mapping[str, str | None],
    weights: abc.Mapping[str, float] | None,
    goal: str | abc.Sequence[str] | None,
) -> tuple[_log.Log, pd.DataFrame | None, dict[str, str], list[str]]:
    """Loads events and, if given, the item table that goes with them."""
    log, columns, notes = read(events, chosen, weights, goal)
    _leaks.check_times(log)
    about = None
    if items is not None:
        log, about = add_items(log, items, columns["item"])
        _leaks.check_items(log, about)
    return log, about, columns, notes
