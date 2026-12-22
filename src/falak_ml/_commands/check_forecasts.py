# SPDX-License-Identifier: SUL-1.0
"""Compares a file of past forecasts with what happened."""

import argparse
import importlib
import pathlib

HELP = "Compare a file of past forecasts with what really happened"

_COLUMNS = {
    "date": "period that is forecast",
    "actual": "outcome",
    "made": "date on which each forecast was made",
    "model": "name of the forecaster",
    "lower": "lower end of a range",
    "upper": "upper end of a range",
    "price": "value of one unit, to count errors in money",
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the files and the columns that can be named."""
    parser.add_argument("file", type=pathlib.Path, help="table of forecasts")
    parser.add_argument(
        "actuals",
        type=pathlib.Path,
        nargs="?",
        help="table of outcomes, if they are not in the first one",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-check-forecasts)",
    )
    columns = parser.add_argument_group(
        "columns, found by their usual names unless you name them"
    )
    for name, text in _COLUMNS.items():
        columns.add_argument(f"--{name}", metavar="COLUMN", help=text)
    columns.add_argument(
        "--item", nargs="+", metavar="COLUMN", help="what is forecast"
    )
    columns.add_argument(
        "--forecast",
        nargs="+",
        metavar="COLUMN",
        help="forecast, or several to compare",
    )
    parser.add_argument(
        "--ahead",
        type=int,
        default=1,
        help="periods between forecast and target if no date says so",
    )
    parser.add_argument(
        "--level", type=float, help="share that the ranges claim, such as 0.8"
    )
    parser.add_argument(
        "--combine",
        choices=("sum", "mean", "last", "first", "min", "max"),
        help="how to combine actuals of shorter periods, such as days",
    )
    parser.add_argument("--season", type=int, help="periods in one season")
    parser.add_argument("--freq", help="spacing of the dates, such as D or MS")


def execute(args: argparse.Namespace) -> None:
    """Prints the report and saves it with every table."""
    folder = args.output or args.file.with_name(
        f"{args.file.stem}-check-forecasts"
    )
    importlib.import_module("falak_ml._folder").check(folder)
    forecast = args.forecast
    if forecast is not None and len(forecast) == 1:
        forecast = forecast[0]
    past = importlib.import_module("falak_ml.forecast.past_forecasts")
    result = past.check_forecasts(
        args.file,
        args.actuals,
        item=args.item,
        forecast=forecast,
        ahead=args.ahead,
        level=args.level,
        combine=args.combine,
        season=args.season,
        freq=args.freq,
        **{name: getattr(args, name) for name in _COLUMNS},
    )
    result.save(folder)
    print(result.report())
    print(f"\nThe report and its tables are in {folder}")
