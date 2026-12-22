# SPDX-License-Identifier: SUL-1.0
"""Judges before any training whether a table can be forecast."""

from collections import abc

from falak_ml.assistant import _files
from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.assistant import access
from falak_ml.forecast import can_predict

_COLUMNS = ["unique_id", "verdict", "gain", "reference", "rows", "more_rows"]


# Each option is one choice of the user.
# pylint: disable-next=too-many-arguments
def judge(
    source: str,
    horizon: str | int,
    *,
    target: str | list[str] | None,
    date: str | list[str] | None,
    series: str | list[str] | None,
    sheet: str | None,
    said: abc.Callable[..., None],
) -> dict:
    """Compares a few quick methods with repeating an old value.

    Args:
        source: Table with dates.
        horizon: How far ahead to forecast.
        target: Column to forecast, if it is not obvious.
        date: Column with the dates, or year, month and day columns.
        series: Columns that name a series.
        sheet: Excel sheet, if not the first one.
        said: Receives the current step.
    """
    frame = _files.read(source, sheet)
    said("Trying quick methods on past dates")
    result = can_predict(
        frame,
        horizon,
        target=_words.named(target, frame),
        date=_words.named(date, frame),
        series=_words.named(series, frame),
        # Measuring how long training takes would itself take minutes.
        times=False,
    )
    found = {
        "file": _words.plain(source, access.LONGEST_PATH),
        "report": _words.lines(result.report()),
    }
    if len(result.table) > 1:
        table = result.table[_COLUMNS].rename(columns={"unique_id": "series"})
        found["by_series"] = _texts.table(table)
    return {"from_file": found}
