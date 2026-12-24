# SPDX-License-Identifier: SUL-1.0
"""Looks for columns to ask about before a table is learned."""

import warnings

import pandas as pd

from falak_ml import forecast
from falak_ml.forecast import _column_roles
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _late
from falak_ml.tables import _spellings

# What is filled in late shows in this many rows, and more take long to read.
_MOST_ROWS = 50_000


def find(command: list[str]) -> tuple[dict[str, str], str]:
    """Reads the table of a command and finds what may be filled in late.

    Args:
        command: table, the file, --target and its column, and more.

    Returns:
        The reason to doubt each column, and the column to predict.
    """
    frame = forecast.read_data(command[1])
    target = _column_roles.by_name(
        frame, command[command.index("--target") + 1]
    )
    return among(frame, target), target


def among(frame: pd.DataFrame, target: str) -> dict[str, str]:
    """Finds what may be filled in late in a table that was read."""
    if len(frame) > _MOST_ROWS:
        frame = frame.sample(_MOST_ROWS, random_state=0).sort_index()
    frame = _columns.convert(frame, [target])
    frame = frame.iloc[_answers.given(frame[target])].reset_index(drop=True)
    merged, _ = _spellings.merge(frame[target])
    inputs = frame.drop(columns=target)
    try:
        answers = _answers.Answers.prepare(merged, None, None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            columns = _columns.inspect(inputs, {})
    except ValueError:
        # Training explains what is wrong with the table.
        return {}
    codes = answers.encode(merged)
    return _late.find(inputs, columns, codes, answers, target)
