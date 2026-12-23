# SPDX-License-Identifier: SUL-1.0
"""Compares how several prices move."""

import argparse
import importlib
import pathlib

HELP = "Find out how prices move together and which pairs belong together"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file."""
    parser.add_argument(
        "file",
        type=pathlib.Path,
        help="table with a date and one column per price, or a name and a "
        "price per row",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-together)",
    )


def execute(args: argparse.Namespace) -> None:
    """Prints the report and saves the tables behind it."""
    stem = f"{args.file.stem}-together"
    folder = args.output or args.file.with_name(stem)
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    markets = importlib.import_module("falak_ml.markets")
    found = markets.prices_together(args.file)
    report = found.report()
    likeness = found.likeness.rename_axis("name").reset_index()
    tables = {
        "pairs.csv": found.pairs,
        "likeness.csv": likeness,
        "together.csv": found.days,
    }
    files.write(folder, {"report.txt": report, **tables})
    print(report)
    print(f"\nThe tables are in {folder}")
