# SPDX-License-Identifier: SUL-1.0
"""Finds future rows whose known inputs are missing or arrived too late."""

from collections import abc
import contextlib
import dataclasses
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _log_tables as tables
from falak_ml.forecast import _ragged
from falak_ml.forecast import _row_errors
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import (
    _normalize,
    _numbers,
    _series_ids,
    _timestamps,
)


def choose(choice: str | abc.Sequence[str], known: tuple[str, ...]):
    """Returns the inputs that may be missing, in the order of known.

    Args:
        choice: "raise" for none, "fallback" for all, or their names.
        known: Every input known in advance.
    """
    if choice == "raise":
        return ()
    if isinstance(choice, str) and choice != "fallback":
        raise ValueError(
            'missing_inputs accepts "raise", "fallback" or a list of names '
            f"from known, not {choice!r}"
        )
    names = known if choice == "fallback" else _ragged.names(choice)
    if not names or not set(names) <= set(known):
        raise ValueError(
            f"missing_inputs needs names listed in known, not {list(names)}"
        )
    return tuple(name for name in known if name in names)


@dataclasses.dataclass(frozen=True)
class Gaps:
    """Future rows on the full forecast grid.

    Attributes:
        rows: One row per series and date, with NaN for a missing input.
        lost: Marks the rows where the model needs a missing input.
        names: Inputs that were examined.
    """

    rows: pd.DataFrame
    lost: np.ndarray
    names: tuple[str, ...]

    def filled(self, history: pd.DataFrame) -> pd.DataFrame:
        """Puts the average of each series in place of the missing values."""
        return self.rows.fillna(_averages(history, self.names, self.rows))


def _averages(history: pd.DataFrame, names, rows) -> pd.DataFrame:
    """Returns the average input of each row's series so far."""
    means = history.groupby("unique_id")[list(names)].mean()
    ids = pd.Series(_series_ids(rows), index=rows.index)
    return means.reindex(ids).set_axis(rows.index)


def _blank(values: pd.Series) -> pd.Series:
    """Marks missing values and the empty text of a CSV file."""
    return values.isna() | values.eq("")


def _parsed(rows: pd.DataFrame, name: str, parse) -> pd.Series:
    """Reads the values that are present, checking each one."""
    if name not in rows:
        return pd.Series(np.nan, rows.index)
    present = ~_blank(rows[name])
    if not present.any():
        return pd.Series(np.nan, rows.index)
    return parse(rows.loc[present, name]).reindex(rows.index)


def _releases(rows: pd.DataFrame) -> pd.Series:
    """Reads when the inputs were known, missing where not stated."""
    known_at = _parsed(rows, "known_at", _timestamps)
    return pd.to_datetime(known_at).dt.as_unit("ns")


def _aligned(source: pd.DataFrame | None, grid: pd.DataFrame) -> pd.DataFrame:
    """Puts the supplied rows on the forecast grid.

    Raises:
        ValueError: Rows repeat or lie outside the forecast.
    """
    if source is None or source.empty:
        return grid
    keys = _normalize(source.assign(y=0.0), ())[tables.KEYS]
    used = ~_row_errors.later(keys, grid)
    if used.any() and not _row_errors.shifted(keys, grid):
        source, keys = source[used], keys[used]
    extra = ~pd.MultiIndex.from_frame(keys).isin(pd.MultiIndex.from_frame(grid))
    if extra.any() or keys.duplicated().any():
        wrong = keys[extra | keys.duplicated().to_numpy()]
        raise ValueError(
            f"Unexpected or repeated future row, {tables.first(wrong)}. "
            "make_future_dataframe lists the rows to supply"
        )
    values = source.drop(columns=tables.KEYS, errors="ignore")
    return grid.merge(
        pd.concat([keys, values.set_axis(keys.index)], axis=1),
        on=tables.KEYS,
        how="left",
    )


def _needed(config, grid: pd.DataFrame) -> pd.DataFrame:
    """Marks the inputs that the model reads at each lead."""
    leads = grid.groupby("unique_id").cumcount() + 1
    choices = dict(config.known_by_horizon)
    return pd.DataFrame(
        {
            name: leads.map(
                lambda lead, name=name: name in choices.get(lead, config.known)
            )
            for name in config.known
        }
    )


def find(
    config, names: tuple[str, ...], source: pd.DataFrame | None, grid
) -> Gaps:
    """Looks for missing values of some known inputs in the future rows.

    An input published on or after the first forecast date counts as missing
    if every known input is examined, because known_at covers all of them.

    Args:
        config: Settings of the predictor.
        names: Known inputs to examine.
        source: Future rows as supplied, or None.
        grid: Every unique_id and ds to forecast.
    """
    rows = _aligned(source, grid)
    values = {name: _parsed(rows, name, _numbers) for name in names}
    if set(names) == set(config.known):
        origin = grid["ds"].min()
        given = pd.DataFrame(values).notna().any(axis=None)
        if given and "known_at" not in rows:
            raise ValueError("Missing columns: ['known_at']")
        releases = _releases(rows)
        late = ~(releases < origin)
        values = {name: column.mask(late) for name, column in values.items()}
        stamp = origin - pd.Timedelta(1, "s")
        values["known_at"] = releases.mask(late, stamp)
    rows = rows.assign(**values)
    needed = _needed(config, grid)[list(names)]
    lost = (rows[list(names)].isna() & needed).any(axis=1)
    return Gaps(rows, lost.to_numpy(), names)


@contextlib.contextmanager
def explained(config, source: pd.DataFrame | None, grid: abc.Callable):
    """Adds which rows lack an input to the error of a failed forecast."""
    try:
        yield
    except ValueError as error:
        if not config.known:
            raise
        try:
            dates = grid()
            lost = {
                name: find(config, (name,), source, dates).lost
                for name in config.known
            }
            every = find(config, config.known, source, dates).lost
        except ValueError:
            raise error from None
        if not every.any():
            raise
        names = [name for name in config.known if lost[name].any()]
        listed = ", ".join(names or config.known)
        text = str(error).removesuffix(".")  # It names the rows already.
        raise ValueError(
            f"{text}. Missing or published too late: {listed} in "
            f"{every.sum()} of {len(dates)} future rows. Fill in the values, "
            'or create the predictor with missing_inputs="fallback" to '
            "forecast such rows with a second model"
        ) from error


def completed(config, history: pd.DataFrame, data: DataSource) -> DataSource:
    """Replaces inputs that never arrived, so that updates can go on.

    Each series gets its average so far. The backup model never reads it.

    Args:
        config: Settings of the predictor.
        history: Every row the predictor has seen.
        data: New rows with outcomes.
    """
    names = list(config.missing_inputs)
    if not names:
        return data
    rows = read_data(data).reset_index(drop=True)
    values = pd.DataFrame(
        {name: _parsed(rows, name, _numbers) for name in names}
    )
    blank = values.isna()
    if not blank.any(axis=None):
        return rows
    rows = rows.assign(**values.fillna(_averages(history, names, rows)))
    if set(names) == set(config.known):
        releases = _releases(rows)
        # The averages were known once the last earlier row was published.
        stamp = history["available_at"].max()
        stamps = releases.mask(blank.any(axis=1) & releases.isna(), stamp)
        rows["known_at"] = stamps
    listed = ", ".join(blank.columns[blank.any()])
    warnings.warn(
        f"Missing {listed} in {int(blank.any(axis=1).sum())} of {len(rows)} "
        "new rows. The main model uses the average of each series instead",
        stacklevel=5,
    )
    return rows
