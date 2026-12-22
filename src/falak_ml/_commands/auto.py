# SPDX-License-Identifier: SUL-1.0
"""Forecasts a file and makes every choice for the user."""

import argparse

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
    _automatic.add_quality(parser)
    _automatic.add_arguments(parser)


def execute(args: argparse.Namespace) -> None:
    """Forecasts a file, prints the report and saves all results.

    Args:
        args: Parsed arguments of the command.
    """
    folder = _automatic.new_folder(args)
    result = _automatic.run(args, args.data, args.horizon)
    _automatic.finish(result, folder)
