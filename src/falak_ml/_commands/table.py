# SPDX-License-Identifier: SUL-1.0
"""Predicts one column of a table from the command line."""

import argparse
import importlib
import pathlib

HELP = "Predict one column of a table from the others"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Describes the options of the command."""
    parser.add_argument(
        "file",
        type=pathlib.Path,
        help="table with known answers. Blank ones are filled in",
    )
    parser.add_argument("--target", required=True, help="column to predict")
    parser.add_argument(
        "--new",
        type=pathlib.Path,
        help="another table whose answers are unknown, instead of the blanks",
    )
    parser.add_argument(
        "--quality",
        choices=("fast", "balanced", "best"),
        default="balanced",
        help="how many models to compare (default: balanced)",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        help="longest time to train, without slower models if it is short "
        "(default: no limit)",
    )
    parser.add_argument("--group", help="column whose rows belong together")
    parser.add_argument("--time", help="column with the time of each row")
    parser.add_argument(
        "--ignore",
        nargs="+",
        default=[],
        metavar="COLUMN",
        help="columns to leave out, such as what is only known afterwards",
    )
    parser.add_argument(
        "--cache",
        help="folder that keeps what was read from photos and texts, so that "
        "a second run is faster",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-table)",
    )


def predictions(model, path, target: str, rows):
    """Adds the answers to new rows, with chances or a low and high value."""
    if "accuracy" in model.leaderboard():
        rows[target] = model.predict(path).to_numpy()
        chances = model.predict_chances(path)
        for label in chances:
            rows[f"chance of {label}"] = chances[label].to_numpy()
        return rows
    found = model.predict_range(path)
    rows[target] = found["prediction"].to_numpy()
    for side in ("lower", "upper"):
        rows[f"{target} {side}"] = found[side].to_numpy()
    return rows


def _open_rows(frame, target: str, folder: pathlib.Path):
    """Returns the rows of a table that lack an answer."""
    answers = importlib.import_module("falak_ml.tables._answers")
    known = answers.given(frame[target])
    rows = frame.drop(index=frame.index[known]).reset_index(drop=True)
    rows.attrs["folder"] = folder  # Photos are named from the table's folder.
    return rows


def _fit(model, args: argparse.Namespace, data) -> None:
    """Trains without a warning about the rows that are predicted next."""
    warnings = importlib.import_module("warnings")
    seconds = None if args.minutes is None else 60 * args.minutes
    with warnings.catch_warnings():
        if args.new is None:
            warnings.filterwarnings("ignore", message=".*without an answer")
        model.fit(data, preset=args.quality, time_limit=seconds)


def _model(tables, frame, target: str, args: argparse.Namespace):
    """Names the columns to use, whatever their capitals."""
    roles = importlib.import_module("falak_ml.forecast._column_roles")
    return tables.TablePredictor(
        target,
        group=args.group and roles.by_name(frame, args.group),
        time=args.time and roles.by_name(frame, args.time),
        roles={roles.by_name(frame, name): "ignored" for name in args.ignore},
        media=tables.MediaSettings(cache=args.cache),
    )


def train(args: argparse.Namespace, frame, folder: pathlib.Path, rows=None):
    """Trains and writes the results to a new folder.

    Args:
        args: Options of the command.
        frame: The table of args.file.
        folder: Folder that doesn't exist yet.
        rows: Table to learn from instead of args.file.

    Returns:
        The model, and how many rows it predicted.
    """
    data = importlib.import_module("falak_ml.forecast.data")
    roles = importlib.import_module("falak_ml.forecast._column_roles")
    tables = importlib.import_module("falak_ml.tables")
    # A wrong file name should show up before training.
    new = data.read_data(args.new) if args.new else None
    target = roles.by_name(frame, args.target)
    # Without another table, the rows without an answer are the new ones.
    if new is None:
        new = _open_rows(frame, target, args.file.parent)
    model = _model(tables, frame, target, args)
    _fit(model, args, args.file if rows is None else rows)
    folder.mkdir(parents=True)
    (folder / "report.txt").write_text(model.report() + "\n", encoding="utf-8")
    model.leaderboard().to_csv(folder / "leaderboard.csv", index=False)
    model.columns().to_csv(folder / "columns.csv", index=False)
    model.held_out_predictions().to_csv(folder / "held_out.csv", index=False)
    model.save(folder / "model.falak")
    if not model.unread_files().empty:
        model.unread_files().to_csv(folder / "unread_files.csv", index=False)
    if len(new):
        found = predictions(model, args.new or new, target, new.copy())
        found.to_csv(folder / "predictions.csv", index=False)
    return model, len(new)


def execute(args: argparse.Namespace) -> None:
    """Trains, prints the report and writes the results to a new folder."""
    folder = args.output or args.file.with_name(f"{args.file.stem}-table")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    data = importlib.import_module("falak_ml.forecast.data")
    model, count = train(args, data.read_data(args.file), folder)
    print(model.report())
    if count:
        print(f"\nPredicted {model.target} in {count:,} rows: predictions.csv")
    print(f"\nResults are in {folder}")
