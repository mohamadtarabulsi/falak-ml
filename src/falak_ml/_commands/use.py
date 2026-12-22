# SPDX-License-Identifier: SUL-1.0
"""Opens a saved model, shows its report and predicts new rows."""

import argparse
import importlib
import pathlib
from typing import Any

from falak_ml._commands import table as tables
from falak_ml._commands import time_to_event

HELP = "Open a saved model to read its report or to predict new rows"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the model, the new rows and the folder."""
    parser.add_argument(
        "model", type=pathlib.Path, help="model.falak or another saved result"
    )
    parser.add_argument("--new", type=pathlib.Path, help="table with new rows")
    parser.add_argument(
        "--trusted",
        action="store_true",
        help="open the model even though that can run code from the file",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the predictions (default: MODEL-use)",
    )


def _table(model: Any, path: pathlib.Path, rows: Any) -> Any:
    """Predicts the column that the model was trained on."""
    return tables.predictions(model, path, model.target, rows)


def _time(model: Any, path: pathlib.Path, rows: Any) -> Any:
    """Adds the chance that it happens by some times."""
    del rows  # The path is read again.
    return time_to_event.new_rows(model, path, None)


def _lists(model: Any, path: pathlib.Path, rows: Any) -> Any:
    """Recommends items to the customers in a table."""
    del path
    if rows.shape[1] == 1:
        return model.recommend(rows.iloc[:, 0])
    events = importlib.import_module("falak_ml.recommend._events")
    return model.recommend(rows[events.customer_column(rows)])


def _groups(model: Any, path: pathlib.Path, rows: Any) -> Any:
    """Puts each row into the nearest group."""
    del path
    return rows.assign(group=model.predict(rows).to_numpy())


def _reactions(model: Any, path: pathlib.Path, rows: Any) -> Any:
    """Orders rows by how much the treatment would change them."""
    del path
    return model.rank(rows)


_ANSWERS = {
    "TablePredictor": _table,
    "SurvivalPredictor": _time,
    "Recommender": _lists,
    "GroupFinder": _groups,
    "UpliftPredictor": _reactions,
}


def _forecast(args: argparse.Namespace) -> None:
    """Forecasts newer data with the settings beside the model.

    A forecast has to start from the latest rows, so the models learn again.
    """
    settings = args.model.with_name("settings.json")
    if not settings.exists():
        raise ValueError(
            f"A forecast needs the settings.json that was saved beside "
            f"{args.model.name}. Run falak-ml auto {args.new} to start anew"
        )
    start = importlib.import_module("falak_ml._commands.start")
    command = ["advanced", str(args.new), str(settings)]
    if args.output:
        command += ["--output", str(args.output)]
    start.run(command)


def _report(model: Any, path: pathlib.Path) -> str:
    """Returns what the model says about itself."""
    if hasattr(model, "report"):
        return model.report()
    saved = path.with_name("report.txt")
    if saved.exists():
        return saved.read_text(encoding="utf-8").rstrip()
    return f"{path.name} holds a {type(model).__name__} without a report."


def execute(args: argparse.Namespace) -> None:
    """Prints the report of a model, or saves its answers to new rows.

    Args:
        args: Parsed arguments of the command.

    Raises:
        ValueError: If the model can't answer new rows, or if opening it can
            run code and the user didn't pass --trusted.
    """
    models = importlib.import_module("falak_ml.checks._models")
    model = models.load(args.model, args.trusted)
    if args.new is None:
        print(_report(model, args.model))
        return
    if models.forecasts(model):
        _forecast(args)
        return
    kind = type(model).__name__
    if kind not in _ANSWERS:
        raise ValueError(
            f"{args.model.name} holds a finished answer ({kind}), which "
            "can't predict new rows. Leave out --new to read it"
        )
    folder = args.output or args.model.with_name(f"{args.model.stem}-use")
    files = importlib.import_module("falak_ml._folder")
    files.check(folder)
    data = importlib.import_module("falak_ml.forecast.data")
    rows = data.read_data(args.new)
    found = _ANSWERS[kind](model, args.new, rows)
    files.write(folder, {"predictions.csv": found})
    print(found.head(5).to_string(index=False))
    print(f"\n{len(found):,} rows are in {folder}, in predictions.csv")
