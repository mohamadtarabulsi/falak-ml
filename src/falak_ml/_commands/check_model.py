# SPDX-License-Identifier: SUL-1.0
"""Checks a finished model on rows that it has not seen."""

import argparse
import importlib
import pathlib

HELP = "Check a finished model or a table of predictions before you use it"

_SAME = (
    *("task", "training", "checks", "inputs", "group", "key", "time"),
    *("irrelevant", "level", "slowest", "horizon", "windows", "freq"),
    *("known", "trusted"),
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the model, the data and the choice of checks."""
    parser.add_argument(
        "model",
        type=pathlib.Path,
        help="saved model, or a table with one prediction per row",
    )
    parser.add_argument(
        "file", type=pathlib.Path, help="rows with answers, not used to train"
    )
    parser.add_argument("--target", help="column with the answers")
    parser.add_argument("--checks", nargs="+", help="checks to run")
    parser.add_argument(
        "--trusted",
        action="store_true",
        help="open the model even though that can run code from the file",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: MODEL-check-model)",
    )
    parser.add_argument(
        "--training", type=pathlib.Path, help="rows used to train the model"
    )
    parser.add_argument("--task", help="binary, multiclass, regression, ...")
    several = {
        "inputs": "columns to pass to the model, in its order",
        "group": "columns whose groups must all do well",
        "irrelevant": "columns that must not matter",
        "known": "forecast inputs that are planned ahead",
    }
    for name, text in several.items():
        parser.add_argument(f"--{name}", nargs="+", metavar="COLUMN", help=text)
    parser.add_argument("--key", metavar="COLUMN", help="who a row is about")
    parser.add_argument("--time", metavar="COLUMN", help="date of each row")
    parser.add_argument(
        "--level", type=float, default=0.8, help="share that ranges claim"
    )
    parser.add_argument(
        "--slowest", type=float, default=1.0, help="most seconds per answer"
    )
    parser.add_argument("--horizon", type=int, help="periods to forecast")
    parser.add_argument(
        "--windows", type=int, default=12, help="past dates to forecast from"
    )
    parser.add_argument("--freq", help="spacing of the dates, such as D or MS")


def execute(args: argparse.Namespace) -> None:
    """Prints the report and saves it with the table of checks."""
    folder = args.output or args.model.with_name(
        f"{args.model.stem}-check-model"
    )
    importlib.import_module("falak_ml._folder").check(folder)
    options = {name: getattr(args, name) for name in _SAME}
    options["known"] = options["known"] or ()
    result = importlib.import_module("falak_ml.checks").check_model(
        args.model, args.file, args.target, **options
    )
    result.save(folder)
    print(result.report())
    print(f"\nThe report and its table are in {folder}")
