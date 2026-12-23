# SPDX-License-Identifier: SUL-1.0
"""Explains how much could be lost with a price."""

import argparse
import importlib
import pathlib

HELP = "Find out how rough a price is and how bad its worst days can get"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, the price and how far to look."""
    parser.add_argument(
        "file", type=pathlib.Path, help="table with a date and a price"
    )
    parser.add_argument(
        "--price",
        metavar="COLUMN",
        help="column with the price (default: found by name)",
    )
    parser.add_argument(
        "--ahead",
        type=int,
        nargs="+",
        metavar="DAYS",
        help="days, or rows of the table, to look ahead (default: 1 5 20)",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-price-risk)",
    )


def execute(args: argparse.Namespace) -> None:
    """Prints the report and saves the tables behind it."""
    stem = f"{args.file.stem}-price-risk"
    folder = args.output or args.file.with_name(stem)
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    markets = importlib.import_module("falak_ml.markets")
    chosen = {"ahead": tuple(args.ahead)} if args.ahead else {}
    found = markets.price_risk(args.file, price=args.price, **chosen)
    report = found.report()
    tables = {
        "risk.csv": found.ahead,
        "prices.csv": found.prices,
        "history.csv": found.history,
        "falls.csv": found.falls,
        "phases.csv": found.phases,
    }
    saved = {name: table for name, table in tables.items() if len(table)}
    files.write(folder, {"report.txt": report, **saved})
    print(report)
    print(f"\nThe tables are in {folder}")
