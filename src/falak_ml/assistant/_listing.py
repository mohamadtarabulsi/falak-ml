# SPDX-License-Identifier: SUL-1.0
"""Lists the tables and results in the allowed folders."""

from collections import abc
import datetime
import itertools
import os

import pandas as pd

from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.assistant import access

_DEPTH = 3
# A folder with more entries than this is not searched to the end.
_MOST_SEEN = 20_000
_MOST_SHOWN = 60


def _walk(folder: os.PathLike) -> abc.Iterator[os.DirEntry]:
    """Yields the visible files and folders, near ones first."""
    level = [folder]
    for _ in range(_DEPTH):
        below = []
        for place in level:
            try:
                with os.scandir(place) as entries:
                    found = sorted(entries, key=lambda entry: entry.name)
            except OSError:  # The user may not open this folder.
                continue
            for entry in found:
                if entry.name.startswith(".") or entry.is_symlink():
                    continue
                if entry.is_dir():
                    below.append(entry.path)
                yield entry
        level = below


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


def files(folders: list[str]) -> dict:
    """Lists the tables and results in these folders, newest first."""
    entries = itertools.chain.from_iterable(map(_walk, folders))
    found = list(itertools.islice(entries, _MOST_SEEN + 1))
    rows = [row for row in map(_row, found) if row]
    # Tables inside a result are its files, not data of the user.
    results = {row["path"] for row in rows if row["kind"] == "result"}
    rows = [
        row
        for row in rows
        # A check lies in the folder of its forecast and is a result itself.
        if row["kind"] == "result"
        or os.path.dirname(row["path"]) not in results
    ]
    names = ["path", "kind", "bytes", "changed"]
    table = pd.DataFrame(rows, columns=names).sort_values(
        "changed", ascending=False
    )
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
    if len(found) > _MOST_SEEN:
        answer["next"] = (
            f"The search stopped after {_MOST_SEEN:,} entries. Ask the user "
            "for the path of a table that is not here."
        )
    return answer
