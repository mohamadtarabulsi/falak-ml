# SPDX-License-Identifier: SUL-1.0
"""Finds rows of a table that are least like the others."""

import dataclasses

import numpy as np
import pandas as pd
from sklearn import ensemble

from falak_ml.forecast import data as sources
from falak_ml.tables import _columns

_FEWEST = 20
_SHOWN = 10
# Quartile widths beyond the middle half at which a number is far out (Tukey),
# and the share of rows below which a name is rare.
_FAR = 3.0
_RARE = 0.005


@dataclasses.dataclass(frozen=True, eq=False)
class UnusualRows:
    """The rows that differ most from the rest.

    Attributes:
        table: The chosen rows, the least usual first. row counts from 1, and
            because names the two cells that stand out most.
        checked: Number of rows that were compared.
    """

    table: pd.DataFrame
    checked: int

    def report(self) -> str:
        """Lists the first rows in plain words."""
        lines = [
            f"The {len(self.table):,} of {self.checked:,} rows least like the "
            "others. Every table has some, so this alone doesn't mean that "
            "something is wrong.",
        ]
        for row in self.table[:_SHOWN].itertuples():
            lines.append(f"- row {row.row:,}: {row.because}")
        if len(self.table) > _SHOWN:
            lines.append(
                f"- and {len(self.table) - _SHOWN:,} more in the table"
            )
        return "\n".join(lines)


def _numbers(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Returns numbers, and how far out each of them is."""
    if pd.api.types.is_datetime64_any_dtype(values):
        values = values.astype("int64").where(values.notna())
    values = values.astype(float)
    values = values.fillna(values.median())
    low, high = values.quantile([0.25, 0.75])
    width = (high - low) or values.std() or 1.0
    beyond = np.maximum(low - values, values - high) / width
    return values, beyond / _FAR


def _names(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Returns how common each name is, and how rare."""
    share = values.map(values.value_counts(normalize=True)).astype(float)
    # A blank cell is not a rare name.
    share = share.fillna(share.max())
    return np.log(share), _RARE / share


def _because(row: int, frame: pd.DataFrame, surprise: pd.DataFrame) -> str:
    """Names the two cells of a row that stand out most."""
    names = surprise.loc[row].nlargest(2).index
    return ", ".join(f"{name} is {frame.at[row, name]}" for name in names)


def _is_name(values: pd.Series) -> bool:
    return values.dtype == object or isinstance(
        values.dtype, (pd.CategoricalDtype, pd.StringDtype)
    )


def _is_id(values: pd.Series) -> bool:
    """Recognizes a column with another value in every row."""
    known = values.nunique()
    if _is_name(values):
        return known > len(values) / 2
    counted = pd.api.types.is_integer_dtype(values) and known == len(values)
    return counted and values.max() - values.min() < 2 * known


def _read(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the columns as numbers and how odd each cell is."""
    inputs, surprise = {}, {}
    typed = _columns.convert(frame)
    for name in typed:
        values = typed[name]
        if values.nunique() > 1 and not _is_id(values):
            read = _names if _is_name(values) else _numbers
            inputs[name], surprise[name] = read(values)
    if not inputs:
        raise ValueError("No column has values that can be compared")
    return pd.DataFrame(inputs), pd.DataFrame(surprise)


def unusual_rows(
    data: sources.DataSource, count: int | None = None
) -> UnusualRows:
    """Ranks rows by how easily they can be told apart from the rest.

    Rows with a number far outside the others or a name that hardly occurs come
    first. The rest is ordered by an isolation forest, which finds rare mixes
    of ordinary values.

    Args:
        data: Table or file with one row per customer, order or machine.
        count: Rows to return. By default one in a hundred, but at least 10.

    Returns:
        The rows, the cells that stand out, and a report.

    Raises:
        ValueError: The table has fewer than 20 rows or no usable column.
    """
    frame = sources.read_data(data).reset_index(drop=True)
    if len(frame) < _FEWEST:
        raise ValueError(f"At least {_FEWEST} rows are needed")
    table, odd = _read(frame)
    forest = ensemble.IsolationForest(n_estimators=300, random_state=0)
    scores = -forest.fit(table).score_samples(table)
    single = odd.max(axis=1).to_numpy()
    # One impossible cell matters more than a rare mix of ordinary ones.
    order = np.lexsort((-scores, -np.where(single > 1, single, 0)))
    chosen = order[: count or max(10, len(frame) // 100)]
    result = frame.iloc[chosen].reset_index(names="row")
    because = [_because(row, frame, odd) for row in result["row"]]
    result.insert(1, "because", because)
    result["row"] += 1
    return UnusualRows(result, len(frame))
