# SPDX-License-Identifier: SUL-1.0
"""Opens the user's tables and creates folders for the results."""

from collections import abc
import contextlib
import os
import pathlib
import secrets
import shutil
import tempfile
from typing import Any

import pandas as pd

from falak_ml.assistant import _download
from falak_ml.assistant import _sizes
from falak_ml.assistant import _words
from falak_ml.assistant import access
from falak_ml.forecast import data as sources


def _moved(path: str) -> ValueError:
    return ValueError(f"{path} was moved or replaced. Start again")


def unmoved(path: str) -> str:
    """Refuses a path that has changed its kind since access approved it.

    A run can wait for minutes before it opens its files. By then a link could
    lead elsewhere, and a pipe in place of a file would block the run forever.

    Raises:
        ValueError: If the path leads somewhere else or to no file or folder.
    """
    known = not os.path.exists(path) or os.path.isfile(path)
    if os.path.realpath(path) != path or not (known or os.path.isdir(path)):
        raise _moved(path)
    return path


@contextlib.contextmanager
def local(source: str) -> abc.Iterator[pathlib.Path]:
    """Yields the file itself, or a temporary copy of a web address."""
    if not source.startswith("https://"):
        path = pathlib.Path(unmoved(source))
        if not path.is_file():
            raise _moved(source)
        try:
            yield path
        except PermissionError as error:
            raise access.closed(path.name) from error
        return
    with tempfile.TemporaryDirectory() as folder:
        yield _download.fetch(source, pathlib.Path(folder), _sizes.MOST_BYTES)


def _names(path: pathlib.Path) -> list[str]:
    """Names the sheets of an Excel file. Other files have none."""
    if path.suffix.lower() not in _sizes.EXCEL:
        return []
    with pd.ExcelFile(path, engine="openpyxl") as book:
        return list(map(str, book.sheet_names))


def _chosen(sheet: str, path: pathlib.Path) -> str:
    """Finds a sheet by the name that an answer showed.

    Raises:
        ValueError: If the file has no such sheet, or no sheets at all.
    """
    names = _names(path)
    if not names:
        raise ValueError(
            f"{path.name} is not an Excel file, so it has no sheet {sheet!r}. "
            "Leave the sheet out"
        )
    found = _words.match(sheet, names)
    if found not in names:
        raise ValueError(
            f"{path.name} has no sheet {sheet!r}. Choose from {names}"
        )
    return found


def read(source: str, sheet: str | None = None) -> pd.DataFrame:
    """Loads a table that access has approved.

    Args:
        source: Real path of the file, or a web address.
        sheet: Name of an Excel sheet. The first one by default.

    Raises:
        ValueError: If the table can't be read or has no such sheet.
    """
    with local(source) as path, _sizes.limited():
        _sizes.check(path)
        name = _chosen(sheet, path) if sheet else 0
        return sources.read_data(path, sheet=name)


def sheets(source: str) -> list[str]:
    """Names the sheets of an Excel file. Other files have none."""
    if access.suffix(source) not in _sizes.EXCEL:
        return []
    with local(source) as path:
        _sizes.check(path)
        return _names(path)


def unread(source: str, sheet: str | None) -> str:
    """Says which sheets were not read, or nothing if one was chosen."""
    names = [] if sheet else sheets(source)
    if len(names) < 2:
        return ""
    return (
        f"Only the first sheet, {names[0]!r}, was read. If the table is in "
        f"another one, pass its name as sheet: {names[1:]}"
    )


def _named(draft: pathlib.Path, wanted: str) -> str:
    """Gives a finished folder its name, with a number if that is taken."""
    folder, count = pathlib.Path(wanted), 1
    while True:
        if not os.path.lexists(folder):
            try:
                draft.rename(folder)
                return str(folder)
            except OSError:
                # Another run may have taken the name a moment ago.
                if not os.path.lexists(folder):
                    raise
        count += 1
        folder = pathlib.Path(f"{wanted}-{count}")


def save(
    wanted: str,
    write: abc.Callable[[pathlib.Path], Any],
    said: abc.Callable[..., None],
) -> str:
    """Writes results so that a folder with that name is always complete.

    Args:
        wanted: Folder to create. It gets a number if the name is taken.
        write: Creates the folder it is given, in one that exists, and fills
            it.
        said: Tells the server what is happening. The server removes the
            hidden draft if the run is stopped before it is finished.

    Returns:
        The folder that was created.
    """
    parent = pathlib.Path(wanted).parent
    unmoved(str(parent))
    draft = parent / f".falak-ml-{secrets.token_hex(8)}"
    said("Saving the results", draft=str(draft))
    parent.mkdir(parents=True, exist_ok=True)
    try:
        write(draft)
        return _named(draft, wanted)
    finally:
        shutil.rmtree(draft, ignore_errors=True)
