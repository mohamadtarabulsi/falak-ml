# SPDX-License-Identifier: SUL-1.0
"""Labeled wide frames and fixed series attributes for Components."""

from typing import Self

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast.panel import _series_ids, _timestamps

_STATIC = "falak_static_columns"
_ORDER = "falak_component_order"
_RESERVED = {
    "ds",
    "y",
    "unique_id",
    "time",
    "component",
    "sample",
    "available_at",
    "known_at",
}


def _labels(index):
    """Normalizes integer or string IDs without mixing them."""
    return pd.Index(_series_ids(pd.DataFrame({"unique_id": index})))


def _names(names):
    """Validates the requested columns before indexing a frame."""
    if isinstance(names, str) or not pd.api.types.is_list_like(names):
        raise ValueError("Expected a sequence of static attribute names")
    names = list(names)
    if any(
        not isinstance(name, str) or not name.strip() or name in _RESERVED
        for name in names
    ) or len(set(names)) != len(names):
        raise ValueError("Expected distinct, non-reserved static column names")
    return names


def static_table(table, labels):
    """Validates and orders a table of fixed attributes indexed by ID."""
    if table is None:
        return None
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("Expected static attributes as a nonempty DataFrame")
    table = table.copy()
    table.index = _labels(table.index)
    if not table.index.is_unique or set(table.index) != set(labels):
        raise ValueError("Expected one static attribute row per component")
    for name in _names(table.columns):
        column = table[name]
        if column.isna().any() or pd.api.types.infer_dtype(column) not in {
            "string",
            "boolean",
            "integer",
            "floating",
        }:
            raise ValueError("Expected complete text or numeric static values")
        if (
            pd.api.types.infer_dtype(column) == "floating"
            and not np.isfinite(column.to_numpy(dtype=float)).all()
        ):
            raise ValueError("Expected finite static attributes")
    table.attrs.clear()
    table.columns = table.columns.copy(deep=True)
    return table.loc[list(labels)]


def read_static(data, static, value):
    """Restores explicitly named or previously exported static columns."""
    if static is None:
        static = data.attrs.get(_STATIC, ())
    names = _names(static)
    if not names:
        return None
    if value in names or not set(names).issubset(data.columns):
        raise ValueError("Expected static columns distinct from the target")
    fields = data[["unique_id", *names]]
    table = fields.drop_duplicates("unique_id").set_index("unique_id")
    if any(
        fields.groupby("unique_id")[name].nunique(dropna=False).gt(1).any()
        for name in names
    ):
        raise ValueError("Static attributes must be constant per component")
    return table


def incomplete(data):
    """Names the first cell that is missing from or repeated in long rows."""
    keys = ["ds", "unique_id", "sample"]
    repeated = data[data.duplicated(keys)]
    if len(repeated):
        row = repeated.iloc[0]
        return f"{row.unique_id} has more than one row for {row.ds}"
    name = data["unique_id"].value_counts().idxmin()
    dates = data["ds"].unique()
    absent = np.setdiff1d(dates, data.loc[data["unique_id"] == name, "ds"])
    if not absent.size:
        return f"{name} misses some of the sample numbers"
    return (
        f"{name} has no row for {len(absent)} of {len(dates)} dates, the "
        f"first is {pd.Timestamp(absent[0])}. Every series needs the same "
        "dates. Fill gaps with split_gaps or read each series on its own"
    )


def ordered(data):
    """Restores component order on in-memory round trips with matching IDs."""
    labels = data.attrs.get(_ORDER)
    if isinstance(labels, (tuple, list)) and all(
        isinstance(label, str) for label in labels
    ):
        actual = data.unique_id.unique()
        if len(labels) == len(actual) and set(labels) == set(actual):
            order = pd.Index(labels).get_indexer(data["unique_id"])
            return data.iloc[np.lexsort((data["sample"], order, data["ds"]))]
    return data


def annotate(frame, labels, static):
    """Adds a stable component order and named fixed attributes."""
    frame.attrs[_ORDER] = tuple(labels)
    if static is not None:
        frame.attrs[_STATIC] = tuple(static.columns)
        indexed = static.loc[frame["unique_id"]]
        for name in static:
            frame[name] = indexed[name].array
    return frame


def xarray_static(array, ids):
    """Reads fixed attributes stored along the component coordinate."""
    names = _names(array.attrs.get(_STATIC, ()))
    if not names:
        return None
    if any(
        name not in array.coords or array.coords[name].dims != ("component",)
        for name in names
    ):
        raise ValueError("Expected static coordinates on the component axis")
    return pd.DataFrame(
        {name: array.coords[name].values for name in names}, index=ids
    )


def annotate_xarray(array, static):
    """Attaches fixed attributes without repeating them over timestamps."""
    if static is not None:
        for name in static:
            array.coords[name] = ("component", static[name].to_numpy(copy=True))
        array.attrs[_STATIC] = tuple(static.columns)
    return array


def _frame(values):
    """Checks a nonempty labeled series or frame with a UTC time index."""
    if isinstance(values, pd.Series):
        name = "series" if values.name is None else values.name
        values = values.to_frame(name=name)
    if not isinstance(values, pd.DataFrame) or values.empty:
        raise ValueError("Expected a nonempty wide DataFrame or Series")
    if isinstance(values.index, pd.MultiIndex):
        raise ValueError("Expected a single timestamp index")
    values = values.copy()
    dates = _timestamps(pd.Series(values.index, name="ds"))
    values.index = pd.DatetimeIndex(dates)
    for labels, name in ((values.index, "date"), (values.columns, "column")):
        if not labels.is_unique:
            repeated = labels[labels.duplicated()][0]
            raise ValueError(f"The {name} {repeated} appears more than once")
    return values


def _layout(columns):
    """Orders draws within components without sorting the components."""
    if not isinstance(columns, pd.MultiIndex):
        return _labels(columns), np.arange(len(columns))
    if columns.nlevels != 2:
        raise ValueError("Expected two column levels for components and draws")
    labels = _labels(columns.get_level_values(0))
    ids = labels.unique()
    draws = columns.get_level_values(1)
    count = draws.nunique()
    if (
        draws.dtype.kind not in "iu"
        or set(draws) != set(range(count))
        or len(columns) != count * len(ids)
    ):
        raise ValueError("Expected a complete grid with zero-based samples")
    return ids, np.lexsort((draws, ids.get_indexer(labels)))


def _release_grid(values, dates, ids):
    """Matches a wide publication schedule to observation labels."""
    if values is None:
        return None
    frame = _frame(values)
    frame.columns = _labels(frame.columns)
    if set(frame.columns) != set(ids) or set(frame.index) != set(dates):
        raise ValueError("Expected releases for the same dates and components")
    return frame.loc[dates, ids].to_numpy()


def _column(values):
    """Checks each numeric column before pandas can combine mixed dtypes."""
    blank = values.isna().to_numpy()
    if blank.any():
        raise ValueError(
            f"{values.name} has {blank.sum()} missing values, the first on "
            f"{values.index[blank.argmax()]}. Fill them first, such as with "
            "split_gaps, or leave out the dates"
        )
    dtype = getattr(values.dtype, "numpy_dtype", None)
    return _arrays.numeric(values.to_numpy(dtype=dtype), values.shape)


def _listed(names):
    """Shows the first names of a long list."""
    shown = ", ".join(names[:5])
    return f"{shown}, ..." if len(names) > 5 else shown


def _count(number, word):
    """Writes 1 date or 2 dates."""
    return f"{number} {word}" if number == 1 else f"{number} {word}s"


class FrameMixin:
    """Wide pandas interchange with labeled publication and attribute grids."""

    def __repr__(self) -> str:
        times, count, draws = self.shape
        dates = self.dates
        span = dates[[0, -1]]
        midnight = (dates == dates.normalize()).all()
        first, last = span.strftime("%Y-%m-%d") if midnight else map(str, span)
        parts = [
            _count(times, "date") + f" from {first} to {last}",
            _count(count, "component") + f": {_listed(self.components)}",
        ]
        if draws > 1:
            parts.append(_count(draws, "sample"))
        if self._available is not None:
            parts.append("release times")
        if self._static is not None:
            parts.append(f"attributes: {_listed(list(self._static))}")
        text = "; ".join(parts)
        return f"Components({text})"

    @property
    def static(self) -> pd.DataFrame | None:
        """Returns a copy of the fixed attributes indexed by series ID."""
        if self._static is None:
            return None
        table = self._static.copy()
        table.columns = table.columns.copy(deep=True)
        table.index = table.index.copy(deep=True)
        return table

    @property
    def available_at(self) -> pd.DataFrame | None:
        """Returns release times indexed by date with one column per ID."""
        if self._available is None:
            return None
        return pd.DataFrame(
            self._available.copy(),
            index=self.dates,
            columns=pd.Index(self.components, name="unique_id"),
        )

    def to_wide(self) -> pd.DataFrame:
        """Exports values, with a sample column level for multiple draws.

        Use available_at and static alongside this frame for a full round trip.
        """
        times, _, draws = self.shape
        columns = pd.Index(self.components, name="unique_id")
        if draws > 1:
            columns = pd.MultiIndex.from_product(
                [columns, range(draws)], names=["unique_id", "sample"]
            )
        return pd.DataFrame(
            self._values.reshape(times, -1).copy(),
            index=self.dates,
            columns=columns,
        )

    @classmethod
    def from_wide(
        cls,
        values: pd.DataFrame | pd.Series,
        *,
        available_at: pd.DataFrame | pd.Series | None = None,
        static: pd.DataFrame | None = None,
    ) -> Self:
        """Reads wide values in row order with optional labeled metadata.

        Args:
            values: Numeric observations indexed by increasing timestamps.
                Columns are IDs or pairs of (ID, zero-based sample).
            available_at: One release time per timestamp and component, matched
                by labels even when the rows or columns use another order.
            static: Fixed attributes indexed by component ID.

        Returns:
            Components in first observed ID order with draws sorted by number.
        """
        data = _frame(values)
        ids, order = _layout(data.columns)
        columns = [_column(data.iloc[:, i]) for i in order]
        return cls(
            np.column_stack(columns).reshape(len(data), len(ids), -1),
            dates=data.index,
            components=ids,
            available_at=_release_grid(available_at, data.index, ids),
            static=static,
        )
