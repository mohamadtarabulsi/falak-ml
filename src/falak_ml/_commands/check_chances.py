# SPDX-License-Identifier: SUL-1.0
"""Compares a file of stated chances with what happened."""

import argparse
import importlib
import pathlib

HELP = "Find out if chances, such as market prices or scores, are honest"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file and its two columns."""
    parser.add_argument(
        "file", type=pathlib.Path, help="table with one row per event"
    )
    parser.add_argument(
        "--chance",
        metavar="COLUMN",
        help="stated chances from 0 to 1 or 0 to 100 (default: found by name)",
    )
    parser.add_argument(
        "--outcome",
        metavar="COLUMN",
        help="whether it happened, as yes and no or 1 and 0",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-check-chances)",
    )


def execute(args: argparse.Namespace) -> None:
    """Prints the verdict and saves the comparison."""
    stem = f"{args.file.stem}-check-chances"
    folder = args.output or args.file.with_name(stem)
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    tables = importlib.import_module("falak_ml.tables")
    found = tables.check_chances(
        args.file, chance=args.chance, outcome=args.outcome
    )
    report = found.report()
    files.write(folder, {"report.txt": report, "chances.csv": found.table})
    print(report)
    print(f"\nThe table is in {folder}")
