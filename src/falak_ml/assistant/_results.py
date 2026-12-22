# SPDX-License-Identifier: SUL-1.0
"""Opens the files of an earlier run."""

from collections import abc
import pathlib

from falak_ml.assistant import _files
from falak_ml.assistant import _forecasts
from falak_ml.assistant import _sizes
from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.tables import _columns

_NEXT = (
    "To change a choice, call forecast_with_settings with this folder as "
    "settings, and with changes."
)


def _text(path: str) -> str:
    """Reads a report or a settings file."""
    with _files.local(path) as place:
        _sizes.check(place)
        return _words.lines(place.read_text("utf-8", errors="replace"))


def _matching(rows, only: abc.Mapping[str, str]):
    """Keeps the rows of one series or class."""
    for name, wanted in only.items():
        column = _words.match(name, rows)
        if column not in rows:
            raise ValueError(f"No column {name!r} in {list(rows)}")
        texts = rows[column].map(_words.plain).str.casefold()
        found = rows[texts == _words.plain(wanted).casefold()]
        if found.empty:
            examples = list(rows[column].drop_duplicates()[:10])
            raise ValueError(f"No {name} {wanted!r}. Some are {examples}")
        rows = found
    return rows


def show(
    files: abc.Mapping[str, str],
    file: str,
    only: abc.Mapping[str, str] | None,
    start: int,
) -> dict:
    """Returns the report, the settings or a part of a table.

    Args:
        files: Real path of each file of the result.
        file: File to show.
        only: Column names with the value that the rows must have.
        start: Rows to skip.
    """
    if file not in files:
        raise ValueError(f"This result has no {file}, only {list(files)}")
    own = {"files": list(files)}
    folder = {"folder": str(pathlib.Path(files[file]).parent)}
    if not file.endswith(".csv"):
        text = _text(files[file])
        if file == "report.txt":
            text = _words.for_tools(text).rstrip()
            own |= {"next": _NEXT} if "settings.json" in files else {}
        return {**own, "from_file": {**folder, file: text}}
    rows = _matching(_files.read(files[file]), only or {})
    if file == "forecast.csv":
        # Series named 3.1 and 3.10 are not the same number.
        rows = rows.assign(**_columns.convert(rows.iloc[:, -3:]))
    else:
        rows = _columns.convert(rows)
    parts = {file: _texts.table(rows, start=start)}
    if file == "forecast.csv" and not only and not start:
        parts = _forecasts.shown(rows)
    return {**own, "from_file": {**folder, **parts}}
