# SPDX-License-Identifier: SUL-1.0
"""Explains what a file of option prices says about the market."""

import argparse
import importlib
import pathlib

HELP = "Read volatility, Greeks and expected moves from option prices"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file and what it may lack."""
    parser.add_argument(
        "file", type=pathlib.Path, help="table with one row per contract"
    )
    parser.add_argument(
        "--on", metavar="DATE", help="when the prices were quoted"
    )
    parser.add_argument(
        "--spot",
        type=float,
        metavar="PRICE",
        help="price of the underlying (default: from the table)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=0.04,
        help="interest per year as a fraction (default: 0.04)",
    )
    parser.add_argument(
        "--shares",
        type=float,
        metavar="COUNT",
        help="units per contract (default: 100, or 1 for coins)",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-options)",
    )


def execute(args: argparse.Namespace) -> None:
    """Prints the report and saves the tables behind it."""
    stem = f"{args.file.stem}-options"
    folder = args.output or args.file.with_name(stem)
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    markets = importlib.import_module("falak_ml.markets")
    found = markets.read_options(
        args.file,
        on=args.on,
        spot=args.spot,
        rate=args.rate,
        shares=args.shares,
    )
    report = found.report()
    tables = {
        "contracts.csv": found.contracts,
        "expiries.csv": found.expiries,
        "strikes.csv": found.strikes,
    }
    saved = {name: table for name, table in tables.items() if len(table)}
    files.write(folder, {"report.txt": report, **saved})
    print(report)
    print(f"\nThe tables are in {folder}")
