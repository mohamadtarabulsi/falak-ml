# SPDX-License-Identifier: SUL-1.0
"""Compares the past forecasts of two models, from one file."""

import argparse
import importlib
import pathlib
import shutil
import tempfile

HELP = "Decide from past forecasts whether to switch to a new model"

_COLUMNS = {
    "date": "period that is forecast",
    "actual": "outcome",
    "made": "date on which each forecast was made",
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, its two forecast columns and the rules."""
    parser.add_argument(
        "file",
        type=pathlib.Path,
        help="past forecasts, with a date, the outcome and a column per model",
    )
    parser.add_argument(
        "--live",
        required=True,
        metavar="COLUMN",
        help="forecasts in use today",
    )
    parser.add_argument(
        "--new",
        required=True,
        metavar="COLUMN",
        help="forecasts of the new model",
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=0.01,
        help="share of the error that the new model must remove to be worth a "
        "switch (default: 0.01)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="chance that the answer is right (default: 0.95)",
    )
    parser.add_argument(
        "--metric", default="mae", help="error to compare (default: mae)"
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-model-trial)",
    )
    columns = parser.add_argument_group(
        "columns, found by their usual names unless you name them"
    )
    for name, text in _COLUMNS.items():
        columns.add_argument(f"--{name}", metavar="COLUMN", help=text)
    columns.add_argument(
        "--item", nargs="+", metavar="COLUMN", help="what is forecast"
    )


def _read(args: argparse.Namespace) -> tuple[dict, object, list[str]]:
    """Returns the forecasts of both models and the outcomes."""
    past = importlib.import_module("falak_ml.forecast.past_forecasts")
    frame = importlib.import_module("falak_ml.forecast").read_data(args.file)
    chosen = {name: getattr(args, name) for name in (*_COLUMNS, "item")}
    chosen = {name: value for name, value in chosen.items() if value}
    chosen["forecast"] = [args.live, args.new]
    notes = []
    table, truth, _ = past.one_table(frame, chosen, notes)
    table["origin"] = table["made" if "made" in table else "ds"]
    names = {"item": "unique_id", "forecast": "prediction", "actual": "y"}
    columns = ["unique_id", "ds", "origin", "prediction"]
    rows = table.rename(columns=names).groupby("model", sort=False)
    return (
        {name: part[columns] for name, part in rows},
        truth.rename(columns=names)[["unique_id", "ds", "y"]],
        notes,
    )


def execute(args: argparse.Namespace) -> None:
    """Replays the forecasts date by date and saves the evidence."""
    folder = args.output or args.file.with_name(f"{args.file.stem}-model-trial")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    if not args.file.exists():
        raise ValueError(f"No file is named {args.file}")
    if args.live == args.new:
        raise ValueError("--live and --new must name two columns")
    forecasts, truth, notes = _read(args)
    with tempfile.TemporaryDirectory() as scratch:
        log = pathlib.Path(scratch, "trial.db")
        trial = importlib.import_module("falak_ml.forecast").ModelTrial(
            "live",
            "new",
            log,
            min_gain=args.min_gain,
            confidence=args.confidence,
            metric=args.metric,
            freq="D",
            replay=True,
        )
        trial.record(forecasts[args.live], forecasts[args.new])
        trial.observe(truth)
        report = trial.report()
        # Results appear only once everything worked.
        folder.mkdir(parents=True)
        shutil.copy(log, folder)
    text = "\n".join([str(report), "", *(f"{note}." for note in notes)])
    (folder / "report.txt").write_text(f"{text}\n", encoding="utf-8")
    report.table.to_csv(folder / "dates.csv", index=False)
    print(text)
    print(f"\nThe error and the evidence for every date are in {folder}")
