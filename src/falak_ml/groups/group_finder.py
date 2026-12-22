# SPDX-License-Identifier: SUL-1.0
"""Finds customers or products that behave alike."""

from collections import abc
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import data as sources
from falak_ml.forecast import objects
from falak_ml.groups import _finding
from falak_ml.groups import _lineup
from falak_ml.groups import _plots
from falak_ml.groups import _profiles
from falak_ml.groups import _reports
from falak_ml.groups import _roles
from falak_ml.groups import _sentences
from falak_ml.groups import _sources
from falak_ml.groups import _training
from falak_ml.tables import _columns

_COUNTS = tuple(range(2, 11))


@dataclasses.dataclass(frozen=True, eq=False)
class _State:
    """Everything a fitted finder needs, replaced as a whole."""

    source: _sources.Source
    items: _sources.Items
    columns: tuple[_columns.Column, ...]
    result: _training.Result

    @property
    def places(self) -> pd.DataFrame:
        """Returns the group, map position and distance of each item."""
        return self.result.places


def _counts(groups: int | abc.Iterable[int] | None) -> tuple[int, ...]:
    """Checks the numbers of groups to try."""
    if groups is None:
        return _COUNTS
    single = isinstance(groups, (int, np.integer))
    counts = (int(groups),) if single else tuple(map(int, groups))
    if not counts or min(counts) < 2:
        raise ValueError("Expected at least 2 groups")
    return counts


class GroupFinder:
    """Finds groups of similar rows, series or customers, if there are any.

    Pass a table with one row per item, a long table of series, or a list of
    purchases. Several methods and numbers of groups are tried. A division is
    only used if it comes back when half of the rows are left out and if few
    rows lie between its groups. Otherwise everything stays one group.
    """

    def __init__(
        self,
        id: str | None = None,  # pylint: disable=redefined-builtin
        time: str | None = None,
        value: str | None = None,
        *,
        kind: str | None = None,
        groups: int | abc.Iterable[int] | None = None,
        roles: abc.Mapping[str, str] | None = None,
        seed: int = 0,
    ):
        """Names the columns. Nothing is needed for an ordinary table.

        Args:
            id: Column that names the customer, product or series.
            time: Column with dates. Together with value it means that an item
                has several rows.
            value: Column with the sales or the amount.
            kind: table, series or transactions. By default, evenly spaced
                dates mean series and others mean transactions. Columns with
                usual names, such as unique_id, ds and y, or Customer ID,
                Order Date and Amount, are found and listed in the report.
            groups: Exact number of groups, or the numbers to try. An exact
                number is used even if the groups are not real.
            roles: How to read a column, as in {"zip": "category"}. Roles are
                number, category, date, text and ignored.
            seed: Fixes every random choice.
        """
        self.given = _sources.Source("", id, time, value)
        self.kind = kind
        self.groups = _counts(groups)
        self._exact = isinstance(groups, (int, np.integer))
        self.roles = dict(roles or {})
        self.seed = seed
        self._fitted: _State | None = None

    @property
    def _state(self) -> _State:
        """Returns what was learned."""
        if self._fitted is None:
            raise ValueError("Call fit first")
        return self._fitted

    def fit(
        self,
        data: sources.DataSource,
        models: abc.Iterable[str] | abc.Mapping[str, Any] | None = None,
        *,
        before: Any = None,
    ) -> "GroupFinder":
        """Compares methods and keeps the best groups.

        Args:
            data: DataFrame or file.
            models: Names from groups.models(), or your own scikit-learn
                clusterers or functions by name. Uses the default set if None.
            before: Only rows before this date are used. Set it to the first
                date you want to forecast, so that the groups don't know what
                happens later.
        """
        frame = sources.read_data(data)
        source = _sources.settle(frame, self.given, self.kind)
        methods = _lineup.choose(models, source.kind, self._exact)
        items = _sources.items(frame, source, before)
        if len(items.rows) < _finding.FEWEST:
            where = f" in {source.item!r}" if source.note else ""
            raise ValueError(
                f"Found {len(items.rows)} {_sentences.NOUNS[source.kind]}"
                f"{where}. Expected at least {_finding.FEWEST} to look for "
                "groups"
            )
        columns = _roles.inspect(items, self.roles, source.kind == "table")
        result = _training.train(
            items, columns, methods, self.groups, self._exact, self.seed
        )
        self._fitted = _State(source, items, columns, result)
        return self

    def predict(self, data: sources.DataSource, *, before=None) -> pd.Series:
        """Returns the group of each item, counted from 1, the largest group.

        Args:
            data: Rows with the columns used in fit. For series and purchases
                pass the history of each item.
            before: Only rows before this date are used. Purchases are counted
                back from it, or else from the last day in fit or in data.
        """
        frame, source = sources.read_data(data), self._state.source
        needed = {source.item, source.time, source.value} - {None}
        if source.kind == "table":
            needed = {
                item.name
                for item in self._state.columns
                if item.role != "ignored"
            } | ({source.item} - {None})
        missing = sorted(map(str, needed.difference(frame.columns)))
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        items = _sources.items(frame, source, before, self._state.items)
        if items.rows.index.empty:
            return pd.Series(index=items.names, name="group", dtype=int)
        items = dataclasses.replace(
            items,
            rows=items.rows.reindex(columns=self._state.items.rows.columns),
        )
        model = self._state.result.model
        labels = model.assign(model.place.transform(items))
        return pd.Series(labels, index=items.names, name="group")

    def add_to(
        self, data: sources.DataSource, *, flags: bool = False
    ) -> pd.DataFrame:
        """Returns the data with the group of each item as a new column.

        Groups come from fit and are not updated with these rows. Items that
        fit didn't see get a missing group. Use predict for them.

        Args:
            data: Table with the same id column as in fit, any number of rows
                per item.
            flags: Adds one column of 0 and 1 per group except the first,
                which suits the static inputs of Predictor.
        """
        name = self._state.source.item
        if name is None:
            raise ValueError(
                "Name the id column in GroupFinder, or use predict(data)"
            )
        frame = sources.read_data(data).copy(deep=False)
        members = self._state.places.set_index("item")["group"]
        labels = frame[name].map(members)
        if len(frame) and labels.isna().all():
            raise ValueError(f"No {name!r} in this data was seen in fit")
        if not flags:
            frame["group"] = labels.astype("Int64")
            return frame
        for group in range(2, members.max() + 1):
            marks = labels.eq(group).astype(float)
            frame[f"group {group}"] = marks.where(labels.notna())
        return frame

    def members(self, group: int | None = None) -> pd.DataFrame:
        """Lists the items with their group, all or those of one group."""
        table = self._state.places[["item", "group"]]
        if group is None:
            return table.copy()
        if group not in set(table["group"]):
            raise ValueError(f"Expected a group from 1 to {len(self.sizes())}")
        return table[table["group"] == group].reset_index(drop=True)

    def sizes(self) -> pd.Series:
        """Counts the items of each group."""
        return self._state.places["group"].value_counts().sort_index()

    def differences(self) -> pd.DataFrame:
        """Lists what sets each group apart from the rest, strongest first."""
        state = self._state
        return _profiles.differences(
            state.items.rows, state.columns, state.places["group"]
        )

    def describe(self) -> list[str]:
        """Returns one plain sentence per group."""
        state = self._state
        return _sentences.describe(
            self.differences(), self.sizes(), state.columns, state.source.kind
        )

    def outliers(self) -> pd.DataFrame:
        """Lists items that are far from all others, the farthest first.

        "times farther" compares the distance to the nearest items with what
        is usual in that area.
        """
        places = self._state.places
        table = places.loc[
            places["outlier"], ["item", "group", "times farther"]
        ]
        return table.sort_values(
            "times farther", ascending=False, ignore_index=True
        )

    def map(self) -> pd.DataFrame:
        """Returns a flat position per item, so that similar ones are close."""
        return self._state.places[["item", "group", "x", "y"]].copy()

    def plot(self) -> Any:
        """Draws the map as a Matplotlib figure. Needs matplotlib."""
        noun = _sentences.NOUNS[self._state.source.kind]
        count = len(self.sizes())
        title = (
            f"{count} groups of {noun}" if count > 1 else f"One crowd of {noun}"
        )
        return _plots.draw(self.map(), title)

    def leaderboard(self) -> pd.DataFrame:
        """Lists every method and number of groups with its test scores."""
        result = self._state.result
        return _reports.board(result.trials, result.chosen)

    def columns(self) -> pd.DataFrame:
        """Shows how each column was read and why any was left out."""
        return pd.DataFrame(map(dataclasses.asdict, self._state.columns))

    def report(self) -> str:
        """Explains the groups and how far to trust them."""
        state = self._state
        lines = _reports.write(
            state.result.trials,
            state.result.chosen,
            self.describe(),
            state.columns,
            state.source.kind,
            (len(state.places), int(state.places["outlier"].sum())),
        )
        failed = [
            f"{name} could not be used: {reason}."
            for name, reason in state.result.failures.items()
        ]
        note = state.source.note
        return "\n".join([lines, *failed, *([note] if note else [])])

    def save(self, path: str | Path) -> None:
        """Stores the fitted finder in one file, with the fitted items."""
        self._state  # pylint: disable=pointless-statement
        objects.save_object(self, path)

    @classmethod
    def load(cls, path: str | Path, *, trusted: bool = False) -> "GroupFinder":
        """Opens a saved finder.

        Args:
            path: File written by save.
            trusted: Confirms that you trust whoever wrote the file, as it
                holds Python objects that can run code.
        """
        result = objects.load_object(path, trusted=trusted)
        if not isinstance(result, cls):
            raise ValueError("Expected a saved GroupFinder")
        return result
