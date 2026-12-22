# SPDX-License-Identifier: SUL-1.0
"""Refuses files that would fill the memory, before they are read."""

from collections import abc
import contextlib
import gzip
import importlib
import os
import pathlib
import re
import sys
import zipfile
import zlib

MOST_BYTES = 200_000_000
_MOST_CELLS = 100_000_000
# A single entry far to the right makes every row of a sheet that wide.
_MOST_IN_SHEET = 20_000_000
_BLOCK = 1 << 20
EXCEL = (".xlsx", ".xlsm")
_PARQUET = (".parquet", ".pq")
_ARROW = (".feather", ".arrow", ".ipc")
# Cells with an entry, such as <c r="B7" s="1"><v>. Empty ones end with />.
_FILLED = re.compile(rb'<c r="([A-Z]{1,3})(\d{1,7})"[^>]*(?<!/)>')
_LONGEST_TAG = 200


def _too_large(path: pathlib.Path, holds: str) -> ValueError:
    return ValueError(
        f"{path.name} holds {holds}. Ask the user for a file with fewer rows, "
        "for example daily totals instead of single orders"
    )


def _damaged(path: pathlib.Path) -> ValueError:
    return ValueError(
        f"{path.name} can't be opened. It is damaged or has a password. Ask "
        "the user to save it again without one"
    )


def _unpacked(path: pathlib.Path) -> int:
    """Counts the bytes of a packed file, up to just over the limit."""
    count = 0
    with gzip.open(path) as stream:
        while count <= MOST_BYTES and (block := stream.read(_BLOCK)):
            count += len(block)
    return count


def _corner(stream) -> tuple[int, int, str]:
    """Finds the last row and column of a sheet that hold something."""
    last, widest, name, rest = 0, 0, "", b""
    while block := stream.read(_BLOCK):
        text = rest + block
        for letters, row in _FILLED.findall(text):
            column = 0
            for letter in letters:
                column = column * 26 + letter - 64
            last = max(last, int(row))
            if column > widest:
                widest, name = column, (letters + row).decode()
        # A tag can continue in the next block.
        rest = text[-_LONGEST_TAG:]
    return last, widest, name


def _check_workbook(path: pathlib.Path) -> None:
    """Checks the unpacked size and looks for entries far off the table."""
    with zipfile.ZipFile(path) as book:
        entries = book.infolist()
        if sum(entry.file_size for entry in entries) > MOST_BYTES:
            raise _too_large(path, f"more than {MOST_BYTES // 10**6} MB")
        for entry in entries:
            if not entry.filename.startswith("xl/worksheets/sheet"):
                continue
            with book.open(entry) as stream:
                rows, columns, name = _corner(stream)
            if rows * columns > _MOST_IN_SHEET:
                raise ValueError(
                    f"A sheet of {path.name} has {rows:,} rows and an entry "
                    f"far to the right, in cell {name}. Ask the user to clear "
                    "that column, or to copy the table to a new file"
                )


def _shape(path: pathlib.Path) -> tuple[int, int]:
    """Counts rows and columns without unpacking them."""
    if path.suffix.lower() in _PARQUET:
        parquet = importlib.import_module("pyarrow.parquet")
        shape = parquet.ParquetFile(path).metadata
        return shape.num_rows, shape.num_columns
    # The reader of Arrow files itself counts rows only since pyarrow 26.
    read = importlib.import_module("pyarrow.dataset").dataset
    table = read(path, format="ipc")
    return table.count_rows(), len(table.schema)


def _check_columnar(path: pathlib.Path) -> None:
    """Counts the cells of a file that stores them in packed columns."""
    try:
        rows, columns = _shape(path)
    except ValueError as error:
        raise _damaged(path) from error
    if rows * columns > _MOST_CELLS:
        raise _too_large(path, f"{rows:,} rows with {columns:,} columns")


def check(path: pathlib.Path) -> None:
    """Refuses a file that would fill the memory or can't be opened.

    Raises:
        ValueError: If the table is too large, damaged or locked.
    """
    ending = path.suffix.lower()
    try:
        size = _unpacked(path) if ending == ".gz" else path.stat().st_size
        if size > MOST_BYTES:
            raise _too_large(path, f"more than {MOST_BYTES // 10**6} MB")
        if ending in EXCEL:
            _check_workbook(path)
        elif ending in (*_PARQUET, *_ARROW):
            _check_columnar(path)
    except (zipfile.BadZipFile, zlib.error, EOFError) as error:
        raise _damaged(path) from error


@contextlib.contextmanager
def limited() -> abc.Iterator[None]:
    """Lets the block take at most half of the memory of the computer.

    Some files unpack to far more than their size, and only reading them shows
    it. Other systems than Linux do not offer such a limit.
    """
    if sys.platform != "linux":
        yield
        return
    resource = importlib.import_module("resource")
    before, most = resource.getrlimit(resource.RLIMIT_AS)
    page = os.sysconf("SC_PAGE_SIZE")
    used = int(pathlib.Path("/proc/self/statm").read_text("ascii").split()[0])
    limit = (used + os.sysconf("SC_PHYS_PAGES") // 2) * page
    if before != resource.RLIM_INFINITY:
        limit = min(limit, before)
    resource.setrlimit(resource.RLIMIT_AS, (limit, most))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (before, most))
