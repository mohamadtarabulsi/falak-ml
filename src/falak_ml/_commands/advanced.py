# SPDX-License-Identifier: SUL-1.0
"""Forecasts a file with the user's own settings."""

import argparse
import importlib
import pathlib

from falak_ml._commands import _automatic

HELP = "Forecast a file with your own settings file"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file and its settings."""
    parser.add_argument(
        "data", help="CSV, Excel, Parquet or JSON file, or its web address"
    )
    parser.add_argument(
        "settings",
        type=pathlib.Path,
        help="settings.json written by auto, with your edits",
    )
    _automatic.add_arguments(parser)


def execute(args: argparse.Namespace) -> None:
    """Forecasts with these settings, prints the report and saves all results.

    Args:
        args: Parsed arguments of the command.
    """
    folder = _automatic.new_folder(args)
    autopilot = importlib.import_module("falak_ml.forecast.autopilot")
    result = autopilot.advanced(
        args.data, args.settings, **_automatic.changes(args.change)
    )
    _automatic.finish(result, folder)
