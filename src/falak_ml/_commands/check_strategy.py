# SPDX-License-Identifier: SUL-1.0
"""Tells skill from luck in a file of trades or daily results."""

import argparse
import importlib
import pathlib

HELP = "Find out if a trading strategy is skill or luck"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, its columns and the ideas that were tried."""
    parser.add_argument(
        "file",
        type=pathlib.Path,
        help="table of trades, daily results or the value of an account",
    )
    parser.add_argument(
        "--returns",
        nargs="+",
        metavar="COLUMN",
        help="results, one column per strategy (default: found by name)",
    )
    parser.add_argument(
        "--date",
        metavar="COLUMN",
        help="day on which a result was known (default: the exit)",
    )
    parser.add_argument(
        "--tried",
        type=int,
        default=1,
        help="ideas that you tried, including those you dropped",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-check-strategy)",
    )


def execute(args: argparse.Namespace) -> None:
    """Prints the verdict and saves the numbers behind it."""
    stem = f"{args.file.stem}-check-strategy"
    folder = args.output or args.file.with_name(stem)
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    forecast = importlib.import_module("falak_ml.forecast")
    found = forecast.check_strategy(
        args.file, returns=args.returns, date=args.date, tried=args.tried
    )
    report = found.report()
    tables = {"strategies.csv": found.table, "days.csv": found.days}
    files.write(folder, {"report.txt": report, **tables})
    print(report)
    print(f"\nThe tables are in {folder}")
