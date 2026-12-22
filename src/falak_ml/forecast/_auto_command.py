# SPDX-License-Identifier: SUL-1.0
"""Run auto and advanced from the command line."""

import argparse
import json
import pathlib
from typing import Any

from falak_ml.forecast import _auto_report
from falak_ml.forecast import autopilot


def _changes(pairs: list[str]) -> dict[str, Any]:
    """Reads NAME=VALUE pairs, with values written as in settings.json."""
    changes = {}
    for pair in pairs:
        name, equals, value = pair.partition("=")
        if not equals:
            raise ValueError(f"--set needs NAME=VALUE, not {pair!r}")
        try:
            changes[name] = json.loads(value)
        except json.JSONDecodeError:
            changes[name] = value
    return changes


def _one(names: list[str] | None) -> str | list[str] | None:
    """Unwraps a single name, since several targets mean several series."""
    return names[0] if names and len(names) == 1 else names


def execute(args: argparse.Namespace) -> None:
    """Forecasts a file, prints the report and saves all results.

    Args:
        args: Parsed arguments of the auto or advanced command.

    Raises:
        FileExistsError: If the output folder exists. It is checked first, as
            training can take long.
    """
    folder = args.output or pathlib.Path(
        f"{pathlib.PurePath(args.data).stem}-forecast"
    )
    if folder.exists():
        raise FileExistsError(
            f"{folder} already exists. Pass a new folder with --output"
        )
    change = _changes(args.change)
    if args.command == "advanced":
        result = autopilot.advanced(args.data, args.settings, **change)
    else:
        result = autopilot.auto(
            args.data,
            args.horizon,
            target=_one(args.target),
            date=_one(args.date),
            series=args.series,
            quality=args.quality,
            pretrained=args.pretrained,
            change=change,
        )
    result.save(folder)
    print(_auto_report.write(result, _auto_report.saved(result, f"{folder}/")))
