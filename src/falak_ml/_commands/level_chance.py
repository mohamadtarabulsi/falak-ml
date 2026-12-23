# SPDX-License-Identifier: SUL-1.0
"""Tells the chance that a price ends above a level."""

import argparse
import importlib
import pathlib

HELP = "Find the chance that a price ends above a level, and what it is worth"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, the levels, the end and the contract."""
    parser.add_argument(
        "file", type=pathlib.Path, help="table with a time and a price"
    )
    parser.add_argument(
        "--level",
        type=float,
        nargs="+",
        required=True,
        metavar="PRICE",
        help="prices to end above",
    )
    end = parser.add_mutually_exclusive_group()
    end.add_argument(
        "--ahead",
        type=int,
        metavar="ROWS",
        help="rows of the table until the end (default: 1)",
    )
    end.add_argument("--until", metavar="TIME", help="date or time of the end")
    parser.add_argument(
        "--price",
        metavar="COLUMN",
        help="column with the price (default: found by name)",
    )
    parser.add_argument(
        "--quote",
        type=float,
        nargs="+",
        metavar="CENTS",
        help="price per level of a contract that pays 1 if it ends above",
    )
    parser.add_argument(
        "--fee",
        type=float,
        default=0.0,
        help="rate of a fee of rate * price * (1 - price), such as 0.07",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-level-chance)",
    )


def execute(args: argparse.Namespace) -> None:
    """Prints the report and saves the tables behind it."""
    stem = f"{args.file.stem}-level-chance"
    folder = args.output or args.file.with_name(stem)
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    markets = importlib.import_module("falak_ml.markets")
    found = markets.level_chance(
        args.file,
        args.level,
        ahead=args.ahead,
        until=args.until,
        price=args.price,
        quotes=args.quote,
        fee=args.fee,
    )
    report = found.report()
    tables = {"levels.csv": found.levels, "replay.csv": found.replay}
    files.write(folder, {"report.txt": report, **tables})
    print(report)
    print(f"\nThe tables are in {folder}")
