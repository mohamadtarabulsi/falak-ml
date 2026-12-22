# SPDX-License-Identifier: SUL-1.0
"""Parses UTF-8 records and validates numeric and timestamp fields."""

from collections import abc
import csv
import datetime
import decimal
import math
import os
import re

_Path = str | os.PathLike[str]

# fromisoformat normalizes offsets such as +01:60 and truncates fractional
# seconds after six digits. Either can change a timing boundary silently.
_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ](?:[01]\d|2[0-3]):[0-5]\d"
    r"(?::[0-5]\d(?:\.\d{1,6}0*)?)?"
    r"(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)",
    re.ASCII,
)
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)


def parse_time(text: str) -> datetime.datetime:
    """Parses a timezone-aware timestamp without losing precision.

    Args:
        text: ISO date and time separated by T or a space, with hours and
            minutes, optional seconds and a Z or ±HH:MM or ±HHMM offset.
            Fractional seconds must be exact multiples of one microsecond.

    Returns:
        The instant in UTC.

    Raises:
        ValueError: Invalid timestamp, offset, precision or UTC range.
    """
    if not _TIMESTAMP.fullmatch(text):
        raise ValueError(
            "Expected an ISO timestamp with Z or a UTC offset and at most "
            "microsecond precision"
        )
    try:
        return datetime.datetime.fromisoformat(text).astimezone(datetime.UTC)
    except (OverflowError, ValueError) as error:
        raise ValueError("Invalid date or UTC instant out of range") from error


def number(text: str) -> float:
    """Parses one finite number for a float64 array.

    Args:
        text: Decimal or scientific notation, optionally signed.

    Returns:
        A float rounded to binary64 precision.

    Raises:
        ValueError: Invalid number, overflow or conversion to an integer
            that changes an exact integer or hides a fractional part.
    """
    text = text.strip()
    if not _NUMBER.fullmatch(text):
        raise ValueError("Expected a finite decimal number")
    try:
        exact = decimal.Decimal(text)
    except decimal.InvalidOperation as error:
        raise ValueError("Decimal exponent out of range") from error
    value = float(exact)
    if not math.isfinite(value):
        raise ValueError("Expected a finite float")
    # A value such as 0.99999999999999999 would pass a binary label check
    # after conversion. Plain integers must stay exact. Scientific notation
    # can use the shortest decimal spelling of a large float like 1e300.
    if (
        value.is_integer()
        and exact != int(value)
        and ("e" not in text.lower() or exact != decimal.Decimal(str(value)))
    ):
        raise ValueError("Float conversion would round to a different integer")
    return value


def column_names(columns: abc.Sequence[str]) -> tuple[str, ...]:
    """Validates ordered column names before building any dictionaries.

    Args:
        columns: Names in their original order.

    Returns:
        A tuple of the original names, without normalization.

    Raises:
        ValueError: Input is not a sequence of unique, nonempty, printable
            strings without surrounding whitespace.
    """
    if isinstance(columns, str) or not isinstance(columns, abc.Sequence):
        raise ValueError("Provide a sequence of column names")
    names = tuple(columns)
    for name in names:
        if (
            not isinstance(name, str)
            or not name
            or name != name.strip()
            or not name.isprintable()
        ):
            raise ValueError(
                "Column names must be printable, nonempty and trimmed"
            )
    if len(names) != len(set(names)):
        raise ValueError("Duplicate column names")
    return names


def _records(path: _Path) -> abc.Iterator[tuple[int, list[str]]]:
    """Preserves physical line numbers even for buffered decoding errors."""
    # Delay rejecting invalid UTF-8 until the CSV reader identifies its row.
    with open(
        path, encoding="utf-8-sig", errors="surrogateescape", newline=""
    ) as source:
        reader = csv.reader(source, strict=True)
        try:
            for cells in reader:
                for cell in cells:
                    if re.search(r"[\x00\udc80-\udcff]", cell):
                        raise ValueError(
                            f"CSV line {reader.line_num}: invalid UTF-8 or NUL"
                        )
                yield reader.line_num, cells
        except csv.Error as error:
            raise ValueError(f"CSV line {reader.line_num}: {error}") from error


def iter_rows(
    path: _Path, *, required: abc.Sequence[str]
) -> abc.Iterator[tuple[int, dict[str, str]]]:
    """Reads a UTF-8 CSV with unique headers and a fixed column count.

    Args:
        path: Input file, optionally with a UTF-8 byte order mark.
        required: Distinct header names that must be present.

    Yields:
        Last physical line number of each record and all its untyped fields.

    Raises:
        OSError: The input cannot be read.
        ValueError: Missing data, invalid header, malformed CSV or wrong width.
    """
    expected = column_names(required)
    records = _records(path)
    line, header = next(records, (0, []))
    if not header:
        raise ValueError("Missing CSV header")
    try:
        names = column_names(header)
    except ValueError as error:
        raise ValueError(f"CSV line {line}: {error}") from error
    missing = set(expected).difference(names)
    if missing:
        columns = ", ".join(sorted(missing))
        raise ValueError(f"CSV line {line}: Missing columns: {columns}")
    has_rows = False
    for line, cells in records:
        if len(cells) != len(names):
            raise ValueError(
                f"CSV line {line}: expected {len(names)} columns, "
                f"got {len(cells)}"
            )
        has_rows = True
        yield line, dict(zip(names, cells, strict=True))
    if not has_rows:
        raise ValueError("The CSV contains no data rows")
