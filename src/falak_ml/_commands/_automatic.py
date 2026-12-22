# SPDX-License-Identifier: SUL-1.0
"""Options and results shared by the commands that forecast a file."""

import argparse
import importlib
import json
import os
import pathlib
from typing import Any


def add_columns(parser: argparse.ArgumentParser) -> None:
    """Declares names for columns that can't be found by themselves."""
    parser.add_argument(
        "--target",
        nargs="+",
        metavar="COLUMN",
        help="Column to forecast (default: found by name)",
    )
    parser.add_argument(
        "--date",
        nargs="+",
        metavar="COLUMN",
        help="Column with the dates, or the year, month and day columns",
    )
    parser.add_argument(
        "--series",
        nargs="*",
        metavar="COLUMN",
        help="Columns that name a series, such as store and product",
    )


def _one(names: list[str] | None) -> str | list[str] | None:
    """Unwraps a single name, since several targets mean several series."""
    return names[0] if names and len(names) == 1 else names


def columns(args: argparse.Namespace) -> dict[str, Any]:
    """Returns the columns that the user named, or None for the others."""
    return {
        "target": _one(args.target),
        "date": _one(args.date),
        "series": args.series,
    }


def add_quality(parser: argparse.ArgumentParser) -> None:
    """Declares how long to search and whether to download a model."""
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


def add_arguments(
    parser: argparse.ArgumentParser, ending: str = "forecast"
) -> None:
    """Declares the output folder and the edits to single settings."""
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help=f"New folder for the results (default: the file name + -{ending})",
    )
    parser.add_argument(
        "--set",
        dest="change",
        metavar="NAME=VALUE",
        action="append",
        default=[],
        help="Replace one setting, such as level=0.9. Repeat for more.",
    )


def changes(pairs: list[str]) -> dict[str, Any]:
    """Reads NAME=VALUE pairs, with values written as in settings.json."""
    change = {}
    for pair in pairs:
        name, equals, value = pair.partition("=")
        if not equals:
            raise ValueError(f"--set needs NAME=VALUE, not {pair!r}")
        try:
            change[name] = json.loads(value)
        except json.JSONDecodeError:
            change[name] = value
    return change


def run(args: argparse.Namespace, data: Any, horizon: int | str) -> Any:
    """Forecasts a file or table with the options of the command."""
    autopilot = importlib.import_module("falak_ml.forecast.autopilot")
    return autopilot.auto(
        data,
        horizon,
        **columns(args),
        quality=args.quality,
        pretrained=args.pretrained,
        change=changes(args.change),
    )


def new_folder(
    args: argparse.Namespace, ending: str = "forecast"
) -> pathlib.Path:
    """Names the folder for the results.

    Args:
        args: Parsed arguments with data and output.
        ending: What follows the name of the file.

    Returns:
        A folder that does not exist yet.

    Raises:
        FileExistsError: If it exists. Ask before training, which can take long.
    """
    folder = args.output or pathlib.Path(
        f"{pathlib.PurePath(args.data).stem}-{ending}"
    )
    if folder.exists():
        raise FileExistsError(
            f"{folder} already exists. Pass a new folder with --output"
        )
    return folder


def finish(result: Any, folder: pathlib.Path) -> None:
    """Saves everything and prints the report."""
    report = importlib.import_module("falak_ml.forecast._auto_report")
    result.save(folder)
    inside = os.path.join(folder, "")
    print(report.write(result, report.saved(result, inside)))
