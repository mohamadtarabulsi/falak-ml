# SPDX-License-Identifier: SUL-1.0
"""Finds values or rows that differ from the rest of a table."""

import argparse
import importlib
import pathlib

from falak_ml._commands import _automatic

HELP = "Find days, or rows, that are far from usual"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, its columns and the folder."""
    parser.add_argument("file", type=pathlib.Path, help="CSV or other table")
    parser.add_argument(
        "--rows",
        action="store_true",
        help="compare rows, such as customers, instead of dates",
    )
    _automatic.add_columns(parser)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-unusual)",
    )


def execute(args: argparse.Namespace) -> None:
    """Prints what stands out and saves it as a table."""
    folder = args.output or args.file.with_name(f"{args.file.stem}-unusual")
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    if args.rows:
        tables = importlib.import_module("falak_ml.tables")
        found = tables.unusual_rows(args.file)
    else:
        forecast = importlib.import_module("falak_ml.forecast")
        found = forecast.unusual_dates(args.file, **_automatic.columns(args))
    report = found.report()
    files.write(folder, {"report.txt": report, "unusual.csv": found.table})
    print(report)
    print(f"\nThe whole list is in {folder}")
