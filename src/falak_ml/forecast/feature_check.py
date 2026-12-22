# SPDX-License-Identifier: SUL-1.0
"""Finds features whose past values depend on later data."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.forecast.data import DataSource, read_data

_COLUMNS = ["feature", "periods_ahead", "rows", "unique_id", "ds"]
_KEYS = ["unique_id", "ds"]
_TIMES = {"unique_id", "ds", "available_at", "known_at"}
_FEWEST = 10
_CUTOFFS = (0.4, 0.53, 0.67, 0.81, 0.95)


def _others(values: pd.Series, rows: np.ndarray, rng) -> pd.Series:
    """Gives the marked rows other values of the same kind and sign."""
    rows = rows & values.notna().to_numpy()
    values = values.copy()
    codes, levels = pd.factorize(values)
    if not pd.api.types.is_numeric_dtype(values) or len(levels) == 2:
        values[rows] = levels[(codes[rows] + 1) % len(levels)]
        return values
    low, high = float(values.min()), float(values.max())
    reach = (high - low) or abs(high) or 1.0
    floor = 0.0 if low >= 0 else low - reach
    drawn = rng.uniform(floor, high + reach, rows.sum())
    if pd.api.types.is_integer_dtype(values):
        drawn = drawn.round().astype("int64")
    values[rows] = drawn
    return values


def _inputs(
    frame: pd.DataFrame, series: pd.Series, known: abc.Sequence[str]
) -> list[str]:
    """Lists the columns that later data can change."""
    if isinstance(known, str) or not set(known) <= set(frame):
        raise ValueError("known must list columns of the data")
    names = [name for name in frame if name not in _TIMES.union(known)]
    counts = frame[names].groupby(series).nunique().max()
    return [name for name in names if name == "y" or counts[name] > 1]


def _table(result) -> pd.DataFrame:
    """Accepts features as a table, column or array."""
    if isinstance(result, pd.Series):
        return result.to_frame(result.name or "feature")
    if isinstance(result, np.ndarray):
        return pd.DataFrame(result).add_prefix("feature_")
    if not isinstance(result, pd.DataFrame):
        raise TypeError("The function must return a DataFrame or a column")
    return result


def _aligned(result: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """Labels each returned row with its series and date."""
    ids = keys["unique_id"]
    if "ds" in result and "unique_id" not in result and ids.nunique() == 1:
        result = result.assign(unique_id=ids.iat[0])
    if not set(_KEYS) <= set(result):
        if not result.index.isin(keys.index).all():
            raise ValueError(
                "Return ds and unique_id with the features, or keep the "
                "index of the data, so each row can be matched to its date"
            )
        result = result.drop(columns=_KEYS, errors="ignore").join(keys)
    if result.duplicated(_KEYS).any():
        raise ValueError("The function returned a series and date twice")
    return result.set_index(_KEYS)


def _moved(before: pd.Series, after: pd.Series) -> np.ndarray:
    """Marks values that differ by more than rounding."""
    if all(map(pd.api.types.is_numeric_dtype, (before, after))):
        before, after = (
            part.to_numpy(dtype=float, na_value=np.nan)
            for part in (before, after)
        )
        sizes = np.abs(before[np.isfinite(before)])
        slack = 1e-9 * sizes.max(initial=0.0)
        return ~np.isclose(before, after, rtol=1e-6, atol=slack, equal_nan=True)
    before, after = map(_messy_text.written, (before, after))
    return before.to_numpy() != after.to_numpy()


class _Checker:
    """Computes the features again after changing part of the data."""

    def __init__(self, function: abc.Callable, frame: pd.DataFrame):
        single = "unique_id" not in frame
        self.keys = frame.assign(
            unique_id="series" if single else frame["unique_id"]
        )[_KEYS]
        if self.keys.isna().any(axis=None) or self.keys.duplicated().any():
            raise ValueError("Each series needs one row per date")
        self.dates = np.unique(self.keys["ds"].to_numpy())
        if len(self.dates) < _FEWEST:
            raise ValueError(f"Use at least {_FEWEST} dates to check features")
        self.place = np.searchsorted(self.dates, self.keys["ds"].to_numpy())
        self._function, self._frame = function, frame
        self._before = self._compute([], self.place < 0)
        if self.moved([], len(self.dates) + 1, len(self.dates)):
            raise ValueError(
                "The function gives different features for the same data. Set "
                "its random seed first"
            )

    def _compute(self, names: list[str], rows: np.ndarray) -> pd.DataFrame:
        """Returns the features after changing the marked rows of inputs."""
        rng = np.random.default_rng(0)
        changed = {
            name: _others(self._frame[name], rows, rng) for name in names
        }
        result = self._function(self._frame.assign(**changed))
        return _aligned(_table(result), self.keys)

    def moved(self, names: list[str], start: int, cut: int) -> list[tuple]:
        """Lists features up to a date that moved with later or own values.

        Args:
            names: Inputs to change.
            start: Position of the first date to change. Equal to cut for the
                target of the cutoff date alone.
            cut: Position of the last date to compare.
        """
        rows = self.place == cut if start == cut else self.place >= start
        before, after = self._before, self._compute(names, rows)
        keys = before.index.union(after.index, sort=False)
        place = np.searchsorted(self.dates, keys.get_level_values("ds"))
        keys, place = keys[place <= cut], place[place <= cut]
        before, after = before.reindex(keys), after.reindex(keys)
        # A column that replaces an input may use its own date.
        skipped = self._frame.columns if start == cut else ()
        return [
            (name, start - place[row], *keys[row])
            for name in before.columns.intersection(after.columns)
            if name not in skipped
            for row in np.flatnonzero(_moved(before[name], after[name]))
        ]


def _report(found: list[tuple]) -> pd.DataFrame:
    """Keeps the farthest look ahead and one example for each feature."""
    table = pd.DataFrame(found, columns=["feature", "periods_ahead", *_KEYS])
    table = table.sort_values("periods_ahead", ascending=False, kind="stable")
    table = table.drop_duplicates(["feature", *_KEYS])
    table["rows"] = table.groupby("feature")["ds"].transform("size")
    return table.drop_duplicates("feature")[_COLUMNS].reset_index(drop=True)


def check_features(
    function: abc.Callable[[pd.DataFrame], pd.DataFrame],
    data: DataSource,
    *,
    known: abc.Sequence[str] = (),
) -> pd.DataFrame:
    """Finds features that use data from after their own date.

    The check replaces every value after a cutoff date, computes the features
    again and compares the rows up to that date. A row that moved has used
    later data. It then replaces only the target on the cutoff date, because
    a feature must not contain the answer of its own date either. Five cutoffs
    are tried.

    Args:
        function: Takes a DataFrame and returns the features as a DataFrame or
            column. It must return ds and unique_id, or keep the index.
        data: Table or data path with ds, any input columns, and optionally y
            and unique_id.
        known: Inputs known in advance, such as prices or holidays. Features
            may use their later values.

    Returns:
        One row per feature that looks ahead, or an empty table. periods_ahead
        is the farthest look ahead that was seen, and 0 means the target of
        the same date. rows counts the affected rows that were seen, and
        unique_id and ds name one of them.

    Raises:
        ValueError: The dates are missing, repeated or fewer than 10, the
            function is random, or its rows cannot be matched to dates.
    """
    frame = read_data(data).reset_index(drop=True)
    if "ds" not in frame:
        raise ValueError("Add a ds column with the date of each row")
    checker = _Checker(function, frame)
    inputs = _inputs(frame, checker.keys["unique_id"], known)
    found = []
    for share in _CUTOFFS:
        cut = int(share * (len(checker.dates) - 1))
        found += checker.moved(inputs, cut + 1, cut)
        if "y" in inputs:
            found += checker.moved(["y"], cut, cut)
    return _report(found)
