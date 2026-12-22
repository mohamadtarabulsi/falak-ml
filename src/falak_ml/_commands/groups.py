# SPDX-License-Identifier: SUL-1.0
"""Finds groups of similar rows, series or customers in a file."""

import argparse
import importlib
import pathlib

HELP = "Find customers, products or series that behave alike"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, its columns and the methods."""
    parser.add_argument("file", type=pathlib.Path, help="CSV or other table")
    parser.add_argument("--id", help="column with the customer or product")
    parser.add_argument("--time", help="column with dates")
    parser.add_argument("--value", help="column with sales or amounts")
    parser.add_argument(
        "--kind",
        choices=("table", "series", "transactions"),
        help="what the rows are (default: decided from the columns)",
    )
    parser.add_argument(
        "--groups", type=int, help="exact number of groups to make"
    )
    parser.add_argument(
        "--models", nargs="+", metavar="NAME", help="methods to compare"
    )
    parser.add_argument("--before", help="use only rows before this date")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-groups)",
    )


def execute(args: argparse.Namespace) -> None:
    """Finds the groups, prints the report and saves the tables."""
    folder = args.output or args.file.with_name(f"{args.file.stem}-groups")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    if not args.file.exists():
        raise ValueError(f"No file is named {args.file}")
    groups = importlib.import_module("falak_ml.groups")
    finder = groups.GroupFinder(
        args.id, args.time, args.value, kind=args.kind, groups=args.groups
    )
    finder.fit(args.file, args.models, before=args.before)
    text = finder.report()
    folder.mkdir(parents=True)
    (folder / "report.txt").write_text(f"{text}\n", encoding="utf-8")
    for name in ("members", "differences", "outliers", "leaderboard", "map"):
        table = getattr(finder, name)()
        table.to_csv(folder / f"{name}.csv", index=False)
    finder.save(folder / "groups.falak")
    print(text)
    print(f"\nTables and the model are in {folder}")
