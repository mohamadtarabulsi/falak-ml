# SPDX-License-Identifier: SUL-1.0
"""Predicts one column of a table from the command line."""

import argparse
import importlib
import pathlib

HELP = "Predict one column of a table from the others"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Describes the options of the command."""
    parser.add_argument(
        "file", type=pathlib.Path, help="table with known answers, as CSV"
    )
    parser.add_argument("--target", required=True, help="column to predict")
    parser.add_argument(
        "--new", type=pathlib.Path, help="table whose answers are unknown"
    )
    parser.add_argument(
        "--quality",
        choices=("fast", "balanced", "best"),
        default="balanced",
        help="how many models to compare (default: balanced)",
    )
    parser.add_argument("--group", help="column whose rows belong together")
    parser.add_argument("--time", help="column with the time of each row")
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


def _predictions(model, path: pathlib.Path, target: str, rows):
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


def execute(args: argparse.Namespace) -> None:
    """Trains, prints the report and writes the results to a new folder."""
    folder = args.output or args.file.with_name(f"{args.file.stem}-table")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    data = importlib.import_module("falak_ml.forecast.data")
    roles = importlib.import_module("falak_ml.forecast._column_roles")
    tables = importlib.import_module("falak_ml.tables")
    # A wrong file name should show up before training.
    new = data.read_data(args.new) if args.new else None
    frame = data.read_data(args.file)
    target = roles.by_name(frame, args.target)
    model = tables.TablePredictor(
        target,
        group=args.group and roles.by_name(frame, args.group),
        time=args.time and roles.by_name(frame, args.time),
        media=tables.MediaSettings(cache=args.cache),
    )
    model.fit(args.file, preset=args.quality)
    report = model.report()
    folder.mkdir(parents=True)
    (folder / "report.txt").write_text(report + "\n", encoding="utf-8")
    model.leaderboard().to_csv(folder / "leaderboard.csv", index=False)
    model.columns().to_csv(folder / "columns.csv", index=False)
    model.held_out_predictions().to_csv(folder / "held_out.csv", index=False)
    model.save(folder / "model.falak")
    if not model.unread_files().empty:
        model.unread_files().to_csv(folder / "unread_files.csv", index=False)
    print(report)
    if new is not None:
        rows = _predictions(model, args.new, target, new)
        rows.to_csv(folder / "predictions.csv", index=False)
    print(f"\nResults are in {folder}")
