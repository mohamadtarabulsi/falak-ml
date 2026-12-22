# SPDX-License-Identifier: SUL-1.0
"""Forecasts a file and makes every choice for the user."""

import argparse
import importlib

from falak_ml._commands import _automatic

HELP = "Forecast a file with every choice made for you"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, the horizon and names for columns that differ."""
    parser.add_argument(
        "data", help="CSV, Excel, Parquet or JSON file, or its web address"
    )
    parser.add_argument(
        "--horizon",
        required=True,
        help='How far ahead: a number of periods or a time such as "4 weeks"',
    )
    _automatic.add_columns(parser)
    parser.add_argument(
        "--quality",
        choices=("fast", "balanced", "best"),
        default="balanced",
        help="How long to look for good models (balanced)",
    )
    parser.add_argument(
        "--no-pretrained",
        dest="pretrained",
        action="store_const",
        const=False,
        help="Never download a model (default: use one if the chronos extra "
        "is installed)",
    )
    _automatic.add_arguments(parser)


def execute(args: argparse.Namespace) -> None:
    """Forecasts a file, prints the report and saves all results.

    Args:
        args: Parsed arguments of the command.
    """
    folder = _automatic.new_folder(args)
    autopilot = importlib.import_module("falak_ml.forecast.autopilot")
    result = autopilot.auto(
        args.data,
        args.horizon,
        **_automatic.columns(args),
        quality=args.quality,
        pretrained=args.pretrained,
        change=_automatic.changes(args.change),
    )
    _automatic.finish(result, folder)
