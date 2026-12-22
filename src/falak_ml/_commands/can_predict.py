# SPDX-License-Identifier: SUL-1.0
"""Says how well a file can be forecast, before any training."""

import argparse
import importlib
import pathlib

HELP = "Find out in seconds whether a file can be forecast, and how well"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, the length of the forecast and the column names."""
    parser.add_argument("file", type=pathlib.Path, help="CSV or other table")
    parser.add_argument(
        "--horizon", type=int, required=True, help="periods to forecast"
    )
    parser.add_argument("--date", default="ds", help="column with the dates")
    parser.add_argument("--target", default="y", help="column to forecast")
    parser.add_argument(
        "--series", default="unique_id", help="column that names each series"
    )
    parser.add_argument(
        "--known",
        nargs="+",
        default=[],
        metavar="COLUMN",
        help="number columns that are known for future dates",
    )
    parser.add_argument(
        "--freq", help="calendar such as D or W-SUN (default: from the dates)"
    )
    parser.add_argument(
        "--no-times",
        action="store_true",
        help="skip the estimate of the training time",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-can-predict)",
    )


def execute(args: argparse.Namespace) -> None:
    """Judges the file, prints the answer and saves it.

    Args:
        args: Parsed arguments of the command.

    Raises:
        ValueError: If the output folder exists or the file does not.
    """
    folder = args.output or args.file.with_name(f"{args.file.stem}-can-predict")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    if not args.file.exists():
        raise ValueError(f"No file is named {args.file}")
    module = importlib.import_module("falak_ml.forecast.can_predict")
    names = {args.date: "ds", args.target: "y", args.series: "unique_id"}
    names = {own: name for own, name in names.items() if own != name}
    found = module.can_predict(
        args.file,
        args.horizon,
        known=args.known,
        freq=args.freq,
        columns=names,
        times=not args.no_times,
    )
    text = found.report()
    folder.mkdir(parents=True)
    (folder / "report.txt").write_text(f"{text}\n", encoding="utf-8")
    found.table.to_csv(folder / "series.csv", index=False)
    if found.times is not None:
        found.times.to_csv(folder / "times.csv", index=False)
    print(text)
    print(f"\nThe answer for each series is in {folder}")
