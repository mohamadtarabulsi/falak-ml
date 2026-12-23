# SPDX-License-Identifier: SUL-1.0
"""Predicts whatever a table can answer, without asking for a column."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import pathlib
import re
import time
import typing

if typing.TYPE_CHECKING:
    import pandas as pd

HELP = "Try every column of a table and fully train the likeliest answers"

# Longest first look, in seconds and as a part of all the time.
_LOOK = 60.0
_LOOK_SHARE = 0.2
# Too little time for any model, in minutes.
_SHORT = 0.03


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Describes the options of the command."""
    parser.add_argument(
        "file",
        type=pathlib.Path,
        help="table with one row per customer, order or machine",
    )
    parser.add_argument(
        "--full",
        type=int,
        default=3,
        metavar="COUNT",
        help="how many columns to train fully (default: 3)",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=5.0,
        help="longest time for everything (default: 5)",
    )
    parser.add_argument(
        "--quality",
        choices=("fast", "balanced", "best"),
        default="balanced",
        help="how many models to compare (default: balanced)",
    )
    parser.add_argument("--time", help="column with the time of each row")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-answers)",
    )


@dataclasses.dataclass
class _Search:
    """The table and what was found out about it so far."""

    args: argparse.Namespace
    folder: pathlib.Path
    frame: pd.DataFrame
    typed: pd.DataFrame
    tried: pd.DataFrame
    order: list
    lines: list[str] = dataclasses.field(default_factory=list)
    trained: dict[str, dict] = dataclasses.field(default_factory=dict)


def _place(folder: pathlib.Path, name: str) -> pathlib.Path:
    """Names a new folder after a column."""
    plain = re.sub(r"[^\w ()+-]+", "_", name).strip()[:60] or "column"
    place, count = folder / plain, 2
    while place.exists():
        place = folder / f"{plain}-{count}"
        count += 1
    return place


def _learnable(frame: pd.DataFrame, name: str, folder: pathlib.Path):
    """Clears answers that are there only once, which no model can test.

    Returns:
        The table, and how many answers were cleared.
    """
    columns = importlib.import_module("falak_ml.tables._columns")
    values = columns.convert(frame[[name]], [name])[name]
    numbers = importlib.import_module("pandas").api.types.is_numeric_dtype
    once = values.map(values.value_counts()).eq(1)
    if numbers(values) or not once.any():
        rows, once = frame.copy(deep=False), once[:0]
    else:
        rows = frame.assign(**{name: frame[name].mask(once)})
    rows.attrs["folder"] = folder  # Photos are named from the table's folder.
    return rows, int(once.sum())


def _described(model, place: pathlib.Path, once: int, count: int) -> list[str]:
    """Says how a model did and what to know before it is used."""
    every = importlib.import_module("falak_ml._commands._every")
    kind, error, guess, usual = every.scores(model.held_out_predictions())
    lines = [f"{model.target}: {every.sentence(kind, error, guess, usual)}."]
    if not model.beats_guess():
        lines.append("  Don't use it. It is no better than a guess.")
    elif error >= guess:
        lines.append("  Its chances still say more than a guess does.")
    lines += [f"  Check first: {doubt}" for doubt in model.doubts()]
    if once:
        rows = "row with an answer of its own"
        if once > 1:
            rows = "rows with an answer of their own"
        lines.append(f"  Left out {once:,} {rows}.")
    if unread := len(model.unread_files()):
        lines.append(f"  {unread:,} files couldn't be read: unread_files.csv")
    if count:
        file = f"{place.name}/predictions.csv"
        lines.append(f"  Filled in {count:,} blank cells: {file}")
    return lines


def _train(search: _Search, name: str, minutes: float) -> None:
    """Trains one column fully and keeps what it found."""
    every = importlib.import_module("falak_ml._commands._every")
    late = importlib.import_module("falak_ml._commands._late_columns")
    log = importlib.import_module("falak_ml._commands._decisions")
    table = importlib.import_module("falak_ml._commands.table")
    warnings = importlib.import_module("warnings")
    args, place = search.args, _place(search.folder, str(name))
    rows, once = _learnable(search.frame, name, args.file.parent)
    found = late.among(rows, name)
    options = argparse.Namespace(
        file=args.file,
        target=str(name),
        new=None,
        quality=args.quality,
        minutes=minutes,
        group=None,
        time=args.time,
        ignore=[other for other in found if other != args.time],
        cache=None,
    )
    with warnings.catch_warnings():
        # The model lists them as doubts.
        warnings.simplefilter("ignore", UserWarning)
        model, count = table.train(options, search.frame, place, rows)
    better = search.tried.set_index("column")["better"][name]
    instead = ", ".join(str(n) for n in search.order[:4] if n != name)
    reason = every.why(search.typed, name, better)
    picked = log.Decision(
        "Column to predict", str(name), log.US, reason, instead
    )
    log.save(place, [picked, *log.late(found, options.ignore, False)])
    lines = _described(model, place, once, count)
    lines += [f"  Left out {other}: it {found[other]}." for other in found]
    print("\n".join(lines), flush=True)
    search.lines += lines
    kind, error, guess, _ = every.scores(model.held_out_predictions())
    search.trained[name] = {
        "trained": "fully",
        "kind": kind,
        "error": error,
        "simple_guess": guess,
        "folder": place.name,
    }


def _train_likeliest(search: _Search, end: float) -> None:
    """Trains one column after the other until enough or the time is over."""
    for name in search.order:
        waiting = search.args.full - len(search.trained)
        minutes = (end - time.monotonic()) / 60
        if not waiting or minutes < _SHORT:
            break
        print(f"\nTraining on {name}", flush=True)
        try:
            _train(search, name, minutes / waiting)
        except ValueError as error:
            print(f"{name} can't be learned: {error}")


def _saved(search: _Search) -> None:
    """Writes the report and one row per column."""
    pd = importlib.import_module("pandas")
    log = importlib.import_module("falak_ml._commands._decisions")
    path = search.folder / "report.txt"
    path.write_text("\n".join(search.lines) + "\n", encoding="utf-8")
    table = search.tried.set_index("column").drop(columns="better")
    table.insert(0, "trained", table["kind"].ne("").map({True: "a little"}))
    table["folder"] = ""
    full = pd.DataFrame.from_dict(search.trained, orient="index")
    table = table.astype({"trained": object})
    table.loc[full.index, full.columns] = full
    rest = [name for name in table.index if name not in search.order]
    table = table.loc[[*search.order, *rest]].fillna({"trained": "no"})
    table.to_csv(search.folder / "answers.csv")
    names, others = list(search.trained), search.order
    instead = [str(name) for name in others if name not in search.trained]
    decision = log.Decision(
        "Columns to train fully",
        ", ".join(map(str, names)),
        log.US,
        "their names and a quick model of every column speak for them",
        ", ".join(instead[:3]),
    )
    log.save(search.folder, [decision])


def _looked(args: argparse.Namespace, folder: pathlib.Path) -> _Search:
    """Tries every column with a quick model and orders them."""
    data = importlib.import_module("falak_ml.forecast.data")
    roles = importlib.import_module("falak_ml.forecast._column_roles")
    every = importlib.import_module("falak_ml._commands._every")
    questions = importlib.import_module("falak_ml._commands._questions")
    tables = importlib.import_module("falak_ml.tables")
    columns = importlib.import_module("falak_ml.tables._columns")
    frame = data.read_data(args.file)
    if args.time:
        args.time = roles.by_name(frame, args.time)
    typed = columns.convert(frame)
    first = questions.unanswered(typed)
    ranked = importlib.import_module("falak_ml._commands._guesses").ranked
    names = [name for name in (first, *ranked(typed)) if name != ""]
    names = [name for name in dict.fromkeys([*names, *frame])]
    names = [name for name in names if name != args.time]
    seconds = min(_LOOK, _LOOK_SHARE * 60 * args.minutes)
    print(
        f"Trying each of {len(names):,} columns with a quick model. "
        f"All of this takes at most {args.minutes:g} minutes."
    )
    tried = tables.try_columns(frame, names, seconds=seconds)
    order = every.order(typed, tried, first)
    return _Search(args, folder, frame, typed, tried, order)


def execute(args: argparse.Namespace) -> None:
    """Tries every column, trains the likeliest and says how each one did.

    Args:
        args: Parsed arguments of the command.

    Raises:
        ValueError: If the folder exists or no column can be learned.
    """
    folder = args.output or args.file.with_name(f"{args.file.stem}-answers")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    if args.full < 1 or args.minutes <= 0:
        raise ValueError("--full and --minutes have to be above 0")
    end = time.monotonic() + 60 * args.minutes
    every = importlib.import_module("falak_ml._commands._every")
    search = _looked(args, folder)
    _train_likeliest(search, end)
    if not search.trained:
        raise ValueError("No column of this table could be learned")
    left = [name for name in search.order if name not in search.trained]
    rest = every.others(search.tried, left)
    print("\n".join(rest))
    search.lines += rest
    _saved(search)
    print(f"\nResults are in {folder}, with a folder for each trained column")
