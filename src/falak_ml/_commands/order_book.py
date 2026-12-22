# SPDX-License-Identifier: SUL-1.0
"""Tests if a file of order book updates tells the next move."""

import argparse
import importlib
import pathlib

HELP = "Find out if bids and asks tell where a price goes next"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, how far to look and the fee."""
    parser.add_argument(
        "file", type=pathlib.Path, help="table with one row per update"
    )
    parser.add_argument(
        "--ahead",
        type=int,
        nargs="+",
        metavar="UPDATES",
        help="updates to look ahead (default: 1 10 100 1000)",
    )
    parser.add_argument(
        "--fee",
        type=float,
        default=0.0,
        help="share of the price that each trade costs, such as 0.0005",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-order-book)",
    )


def execute(args: argparse.Namespace) -> None:
    """Prints the report and saves the tables behind it."""
    stem = f"{args.file.stem}-order-book"
    folder = args.output or args.file.with_name(stem)
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    markets = importlib.import_module("falak_ml.markets")
    chosen = {"ahead": tuple(args.ahead)} if args.ahead else {}
    found = markets.read_order_book(args.file, fee=args.fee, **chosen)
    report = found.report()
    tables = {"updates.csv": found.updates, "signals.csv": found.tests}
    files.write(folder, {"report.txt": report, **tables})
    print(report)
    print(f"\nThe tables are in {folder}")
