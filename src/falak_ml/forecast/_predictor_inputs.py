# SPDX-License-Identifier: SUL-1.0
"""Separates future inputs from the outcomes that score a forecast."""

import warnings

import pandas as pd

from falak_ml.forecast import _callers
from falak_ml.forecast import _log_tables as tables
from falak_ml.forecast import _row_errors
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _column, _normalize, _timestamps


def _check(rows: pd.DataFrame, expected: pd.DataFrame, known: bool) -> None:
    """Names the first row that breaks the grid of the next horizon."""
    message = "Expected one observation per future ID and date"
    keys = pd.MultiIndex.from_frame(rows[tables.KEYS])
    grid = pd.MultiIndex.from_frame(expected)
    wrong = ~keys.isin(grid) | keys.duplicated()
    if wrong.any():
        raise ValueError(
            f"{message}. Unexpected or repeated row, "
            f"{tables.first(rows[wrong])}. make_future_dataframe lists the "
            "rows to supply"
        )
    absent = ~grid.isin(keys)
    if known and absent.any():
        raise ValueError(
            f"{message}. No row for {tables.first(expected[absent])}. Add it "
            "with its known inputs, and a blank y if the outcome is unknown"
        )


def _observed(rows: pd.DataFrame, total: int) -> pd.DataFrame:
    """Keeps the rows with an outcome and says how many are left out."""
    present = rows["y"].notna()
    if present.all() and len(rows) == total:
        return rows
    if not present.any():
        raise ValueError("Expected a y to score, but every row is blank")
    left = int(total - present.sum())
    warnings.warn(
        f"{left} of {total} forecasts have no y and don't count in the scores",
        stacklevel=_callers.depth(),
    )
    return rows[present]


def split(
    config, expected: pd.DataFrame, data: DataSource
) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    """Separates forecast inputs from the outcomes of the next horizon.

    Rows without an outcome supply their inputs but are not scored.
    """
    source = read_data(data).reset_index(drop=True)
    actuals = _normalize(source, ())
    _check(actuals, expected, bool(config.known))
    actuals = _observed(actuals, len(expected))
    if "available_at" in source:
        releases = _column(
            source.loc[actuals.index, "available_at"], actuals, _timestamps
        )
        actuals = actuals.assign(available_at=releases)
        if (actuals["available_at"] < actuals["ds"]).any():
            raise _row_errors.early(actuals, actuals["available_at"])
    else:
        actuals = actuals.assign(available_at=actuals["ds"])
    actuals = actuals.sort_values(tables.KEYS, ignore_index=True)
    future = source.drop(columns="y") if config.known else None
    return future, actuals[[*tables.KEYS, "y", "available_at"]].rename(
        columns={"y": "actual"}
    )
