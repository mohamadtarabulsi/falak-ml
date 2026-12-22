# SPDX-License-Identifier: SUL-1.0
"""Repairs a table with dates and lists every change."""

import argparse
import importlib
import pathlib

from falak_ml._commands import _automatic

HELP = "Repair a table with dates and list every change"

_ROLES = {"target": "value", "date": "date", "series": "series"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, its columns and the folder."""
    parser.add_argument("file", type=pathlib.Path, help="CSV or other table")
    _automatic.add_columns(parser)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-clean)",
    )


def _name(columns: str | list[str], other: str) -> str:
    """Names a role after its column, or plainly if it has several."""
    names = [columns] if isinstance(columns, str) else list(columns or ())
    return names[0] if len(names) == 1 else other


def _renamed(table, target: str, date: str, series: str):
    """Gives a table the names that its columns had in the file."""
    if "unique_id" in table and table["unique_id"].nunique() < 2:
        table = table.drop(columns="unique_id")
    return table.rename(columns={"unique_id": series, "ds": date, "y": target})


def execute(args: argparse.Namespace) -> None:
    """Prints what was repaired and saves the repaired table beside it."""
    folder = args.output or args.file.with_name(f"{args.file.stem}-clean")
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    data = importlib.import_module("falak_ml.forecast.data")
    planner = importlib.import_module("falak_ml.forecast._auto_plan")
    named = _automatic.columns(args)
    plan = planner.Plan(
        fixed={name: value for name, value in named.items() if value}
    )
    result = planner.rows(plan, data.read_data(args.file))[0]
    names = [_name(plan.values[role], other) for role, other in _ROLES.items()]
    tables = {
        "clean.csv": _renamed(result.data, *names),
        "changes.csv": _renamed(result.changes, *names),
        "to_look_at.csv": _renamed(result.findings, *names),
    }
    report = str(result)
    files.write(folder, {"report.txt": report, **tables})
    print(report)
    print(f"\nThe repaired table and the list of changes are in {folder}")
