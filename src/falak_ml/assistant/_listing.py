# SPDX-License-Identifier: SUL-1.0
"""Lists the tables and results in the allowed folders."""

import collections
from collections import abc
import datetime
import itertools
import os

import pandas as pd

from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.assistant import access

# A search ends after this many tables and folders in one allowed folder.
_MOST_SEEN = 20_000
_MOST_SHOWN = 60


def _wanted(entry: os.DirEntry) -> bool:
    """Tells folders and tables from hidden files, links and all the rest."""
    # Only Windows has junctions, and only newer versions of Python see them.
    junction = getattr(entry, "is_junction", bool)
    # Excel keeps a file such as ~$sales.xlsx beside an open workbook.
    unseen = entry.name.startswith((".", "~$"))
    if unseen or entry.is_symlink() or junction():
        return False
    return entry.is_dir() or access.suffix(entry.name) in access.READABLE


def _walk(folder: os.PathLike) -> abc.Iterator[os.DirEntry]:
    """Yields the visible tables and folders, near ones first."""
    places = collections.deque([folder])
    while places:
        try:
            with os.scandir(places.popleft()) as entries:
                found = sorted(filter(_wanted, entries), key=lambda e: e.name)
        except OSError:  # The user may not open this folder.
            continue
        places.extend(entry.path for entry in found if entry.is_dir())
        yield from found


def _row(entry: os.DirEntry) -> dict | None:
    """Describes a table or a folder with results."""
    if entry.is_dir():
        if not os.path.isfile(os.path.join(entry.path, "report.txt")):
            return None
        kind, size = "result", None
    elif access.suffix(entry.name) in access.READABLE:
        kind, size = "table", entry.stat().st_size
    else:
        return None
    changed = datetime.datetime.fromtimestamp(entry.stat().st_mtime)
    return {
        "path": entry.path,
        "kind": kind,
        "bytes": size,
        "changed": changed.isoformat(" ", "minutes"),
    }


def _rows(entries: abc.Iterable[os.DirEntry]) -> list[dict]:
    """Describes the tables and results, newest first."""
    rows = [row for row in map(_row, entries) if row]
    # Tables inside a result are its files, not data of the user.
    results = {row["path"] for row in rows if row["kind"] == "result"}
    rows = [
        row
        for row in rows
        # A check lies in the folder of its forecast and is a result itself.
        if row["kind"] == "result"
        or os.path.dirname(row["path"]) not in results
    ]
    rows.sort(key=lambda row: row["changed"], reverse=True)
    # Most JSON files are settings of other programs, so they come last.
    return sorted(rows, key=lambda row: access.suffix(row["path"]) == ".json")


def files(folders: list[str]) -> dict:
    """Lists the tables and results in these folders."""
    most = _MOST_SEEN + 1
    seen = [[*itertools.islice(_walk(place), most)] for place in folders]
    # A folder can lie in another one.
    found = {entry.path: entry for entries in seen for entry in entries}
    names = ["path", "kind", "bytes", "changed"]
    table = pd.DataFrame(_rows(found.values()), columns=names)
    answer = {
        "from_file": {
            "folders": [
                _words.plain(folder, access.LONGEST_PATH) for folder in folders
            ],
            "files": _texts.table(
                table, _MOST_SHOWN, longest=access.LONGEST_PATH
            ),
        }
    }
    if any(len(entries) == most for entries in seen):
        answer["next"] = (
            f"The search of a folder stopped after {_MOST_SEEN:,} tables and "
            "folders. Ask the user for the path of a table that is not here."
        )
    return answer
