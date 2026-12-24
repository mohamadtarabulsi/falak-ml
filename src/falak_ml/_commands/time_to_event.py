# SPDX-License-Identifier: SUL-1.0
"""Predicts when customers leave or machines fail, from a file."""

import argparse
import importlib
import pathlib

HELP = "Predict when something happens, such as a failure or a cancellation"


def _times(text: str) -> list[float]:
    """Reads times such as 30,90."""
    try:
        return [float(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "expected numbers with commas between them, such as 30,90"
        ) from None


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the columns with time, the inputs and the results."""
    parser.add_argument("file", type=pathlib.Path, help="CSV or other table")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-time-to-event)",
    )
    time = parser.add_argument_group("time as a number")
    time.add_argument("--duration", help="column with the time so far")
    time.add_argument("--event", help="column that says if it happened")
    time.add_argument(
        "--happened", help="value of that column that means it happened"
    )
    dates = parser.add_argument_group("time as dates")
    dates.add_argument("--start", help="column with the first date")
    dates.add_argument("--end", help="column with its date, empty if not yet")
    dates.add_argument("--as-of", help="last date the file covers")
    parser.add_argument(
        "--entry",
        help="column with the time or date at which watching began, or one "
        "date for all rows",
    )
    parser.add_argument("--unit", help="hours, days, weeks, months or years")
    parser.add_argument(
        "--times", type=_times, help="times to predict, such as 30,90"
    )
    parser.add_argument("--group", help="column whose rows belong together")
    parser.add_argument(
        "--ignore",
        nargs="+",
        default=[],
        metavar="COLUMN",
        help="columns that were filled in after the fact",
    )
    parser.add_argument(
        "--models", nargs="+", metavar="NAME", help="models to compare"
    )
    parser.add_argument(
        "--new", type=pathlib.Path, help="file with new rows to predict"
    )


def _running(predictor, data, times):
    """Adds the chances from now on to the rows still running."""
    warnings = importlib.import_module("warnings")
    with warnings.catch_warnings():
        # The table shows an empty cell for each chance beyond the data.
        warnings.filterwarnings("ignore", message=".*reach beyond")
        chances = predictor.remaining(data, times)
    lasting = predictor.predict_time(data, from_now=True)
    table = data.join(chances.add_prefix("chance within "))
    table = table.join(lasting["in_words"].rename("typically happens"))
    return table[lasting["in_words"] != "has happened"]


def _fit(predictor, data, models) -> None:
    """Trains without the warning on inputs that the report questions."""
    warnings = importlib.import_module("warnings")
    leaks = importlib.import_module("falak_ml.forecast._input_leaks")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", leaks.LeakageWarning)
        predictor.fit(data, models)


def new_rows(predictor, path, times):
    """Adds the chances since the start to new rows."""
    data = importlib.import_module("falak_ml.forecast").read_data(path)
    chances = predictor.predict_chances(data, times).add_prefix("chance by ")
    typical = predictor.predict_time(data)["in_words"]
    return data.join(chances).join(typical.rename("typically happens"))


def execute(args: argparse.Namespace) -> None:
    """Trains, prints the report and saves chances and tables."""
    folder = args.output or args.file.with_name(
        f"{args.file.stem}-time-to-event"
    )
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    for path in (args.file, args.new):
        if path is not None and not path.exists():
            raise ValueError(f"No file is named {path}")
    survival = importlib.import_module("falak_ml.survival")
    named = "duration event happened start end as_of entry unit group".split()
    predictor = survival.SurvivalPredictor(
        **{name: getattr(args, name) for name in named},
        roles={name: "ignored" for name in args.ignore},
    )
    data = importlib.import_module("falak_ml.forecast").read_data(args.file)
    _fit(predictor, data, args.models)
    tables = {
        "leaderboard": predictor.leaderboard(),
        "importance": predictor.importance(),
        "risk_factors": predictor.risk_factors(),
        "calibration": predictor.calibration(),
        "still_running": _running(predictor, data, args.times),
    }
    if args.new:
        tables["new_rows"] = new_rows(predictor, args.new, args.times)
    folder.mkdir(parents=True)
    report = predictor.report()
    (folder / "report.txt").write_text(f"{report}\n", encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    predictor.save(folder / "model.falak")
    print(report)
    print(f"\nTables and the model are in {folder}")
