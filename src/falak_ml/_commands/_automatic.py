# SPDX-License-Identifier: SUL-1.0
"""Options and results shared by the auto and advanced commands."""

import argparse
import importlib
import json
import pathlib
from typing import Any


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the output folder and the edits to single settings."""
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="New folder for the results (default: the file name + -forecast)",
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


def new_folder(args: argparse.Namespace) -> pathlib.Path:
    """Names the folder for the results.

    Raises:
        FileExistsError: If it exists. Ask before training, which can take long.
    """
    folder = args.output or pathlib.Path(
        f"{pathlib.PurePath(args.data).stem}-forecast"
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
    print(report.write(result, report.saved(result, f"{folder}/")))
