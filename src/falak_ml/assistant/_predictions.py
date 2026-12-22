# SPDX-License-Identifier: SUL-1.0
"""Predicts one column of a table without dates."""

from collections import abc
import pathlib
import warnings

import numpy as np
import pandas as pd

from falak_ml import tables
from falak_ml.assistant import _copies
from falak_ml.assistant import _files
from falak_ml.assistant import _open_rows
from falak_ml.assistant import _outcomes
from falak_ml.assistant import _texts
from falak_ml.assistant import _totals
from falak_ml.assistant import _words
from falak_ml.tables import _columns
from falak_ml.tables import _new_rows

FILES = {
    "predictions.csv": "the rows without an answer, with their predictions",
    "report.txt": "the report",
    "leaderboard.csv": "every model with its score on rows it never saw",
    "importance.csv": "how much worse the score gets without each input",
    "model.falak": "the trained models, for use in Python",
}
_NEXT = (
    "Give the score beside that of always guessing the average. If an input is "
    "only known after the answer, run again and name it in ignore."
)
_NOTHING = (
    "No row waits for an answer, so nothing was predicted. Tell the user, and "
    "ask for the rows to predict, which can be in another table. A row whose "
    "answer is a word such as unknown waits only if that cell is cleared. "
)
_LEVEL = 0.8
# Most answers whose chances get a column each.
_MOST_CHANCES = 5
_RIGHT = "chance that this prediction is right"
# What predictions.csv holds beside the predictions, and how to use it.
_RANGE = (
    " and a range that should hold about 8 of 10 real values",
    "",
)
_EACH = (
    " and the chance of every possible answer",
    " To find the rows at risk, sort predictions.csv by the column named "
    "'chance of' and the answer that the user asks about. The predicted "
    "answer alone hides them, since a rare answer is seldom the likeliest.",
)
_ONE = (
    f". The column '{_RIGHT}' belongs to the predicted answer",
    f" The column '{_RIGHT}' belongs to the predicted answer. It doesn't show "
    "which rows are likely to get any other answer.",
)


def _column(name: str, frame: pd.DataFrame) -> str:
    """Finds a column by the way its name was shown."""
    found = _words.match(name, frame)
    if found not in frame:
        raise ValueError(f"No column {name!r} in {list(frame)}")
    return found


def _named(
    frame: pd.DataFrame, apart: abc.Iterable[str | None], ignore: list[str]
) -> tuple[list[str | None], dict[str, str]]:
    """Finds the columns that the user named, and leaves out those to ignore.

    Args:
        frame: Table with an answer in some rows.
        apart: Target, group and time. The first two are never inputs.
        ignore: Columns to leave out.
    """
    found = [name and _column(name, frame) for name in apart]
    unused = [_column(name, frame) for name in ignore]
    return found, {n: "ignored" for n in unused if n not in found[:2]}


def _inputs(
    known: pd.DataFrame, apart: abc.Iterable[str | None], roles: dict[str, str]
) -> tuple[_columns.Column, ...]:
    """Decides how to read each input, as the training will do."""
    inputs = known.drop(columns=[name for name in apart if name])
    return _columns.inspect(_columns.convert(inputs), roles, files=True)


def _new(
    source: str, sheet: str | None, frame: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, list[str]]:
    """Opens the rows to predict and refuses those of the training table.

    Returns:
        The rows, and notes on how they were read.
    """
    rows = _open_rows.renamed(_files.read(source, sheet), frame)
    rows, notes = _totals.complete(rows, frame)
    if rows.empty:
        raise ValueError(
            "The table with the rows to predict has no rows. Name another "
            "table or sheet"
        )
    if rows.equals(frame):
        sheets = _files.sheets(source)
        other = f" or, in new_sheet, another of {sheets}" if sheets else ""
        raise ValueError(
            "The rows to predict are the same as the rows of file. Leave out "
            f"new_rows and new_sheet to fill the blanks in {target!r}, or name "
            f"another table{other}"
        )
    done = 0
    if target in rows:
        done = (~_outcomes.waits(rows[target])).sum()
    if not done:
        return rows.drop(columns=target, errors="ignore"), notes
    note = (
        f"{done:,} of the {len(rows):,} rows to predict already had an answer "
        f"in {target}. The column is kept beside the predictions"
    )
    return rows, [*notes, note]


def _short(labels: abc.Iterable[str]) -> list[str]:
    """Shortens answers so that each still has a name of its own.

    Long answers that begin alike also keep their ends, and get a number if
    those are alike too.
    """
    names = [_words.plain(label, 60) for label in labels]
    if len(set(names)) == len(names):
        return names
    whole = [_words.plain(label, 10_000) for label in labels]
    names = [
        text if len(text) <= 60 else f"{text[:30]}…{text[-29:]}"
        for text in whole
    ]
    return [
        name if names.count(name) == 1 else f"{name} ({place})"
        for place, name in enumerate(names, start=1)
    ]


def _chances(
    predictor: tables.TablePredictor, rows: pd.DataFrame, point: pd.Series
) -> tuple[dict, tuple[str, str]]:
    """Names each chance by its answer, or says that it is of the prediction."""
    chances = predictor.predict_chances(rows)
    if chances.shape[1] <= _MOST_CHANCES:
        names = [f"chance of {name}" for name in _short(chances)]
        return dict(zip(names, chances.to_numpy().T)), _EACH
    # A rare class can be named although another one is likelier.
    places = np.arange(len(rows)), chances.columns.get_indexer(point)
    return {_RIGHT: chances.to_numpy()[places]}, _ONE


def _answer(
    predictor: tables.TablePredictor, rows: pd.DataFrame, known: pd.Series
) -> tuple[dict, tuple[str, str]]:
    """Predicts new rows, with a range or with chances.

    Args:
        predictor: Trained models.
        rows: Rows to predict.
        known: Answers of the other rows. If none is below zero, as for
            prices, no prediction is either.

    Returns:
        New columns, and what to say about the file and about using it.
    """
    # Answers show 80 letters of a name, which must include what is added.
    name = _words.plain(known.name, 60)
    point = predictor.predict(rows)
    try:
        bounds = predictor.predict_range(rows, level=_LEVEL)
    except ValueError:  # Classes have chances instead of a range.
        chances, words = _chances(predictor, rows, point)
        added = {f"predicted {name}": point, **chances}
    else:
        words = _RANGE
        if known.min() >= 0:
            bounds = bounds.clip(lower=0)
        added = {
            f"predicted {name}": bounds["prediction"],
            f"{name} low": bounds["lower"],
            f"{name} high": bounds["upper"],
        }
    while set(rows).intersection(added):
        added = {f"new {label}": values for label, values in added.items()}
    return added, words


def _write(folder: pathlib.Path, predictor, texts: str, frames: dict) -> None:
    """Fills a new folder and never follows a link that is already in it."""
    folder.mkdir(parents=True)
    for name, frame in frames.items():
        frame.to_csv(folder / name, index=False, mode="x")
    with (folder / "report.txt").open("x", encoding="utf-8") as stream:
        stream.write(texts + "\n")
    predictor.save(folder / "model.falak")


def _listed(title: str, notes: list[str]) -> list[str]:
    """Writes a part of the report, unless there is nothing to say."""
    lines = [f"- {note}" for note in notes]
    return ["\n".join([title, *lines])] if lines else []


def _report(
    predictor: tables.TablePredictor,
    doubts: list[str],
    notes: list[str],
) -> str:
    """Adds doubts about the score, and what was read differently."""
    score, *more = predictor.report().split("\n\n")
    return "\n\n".join(
        [
            score,
            *_listed("Please check:", doubts),
            *more,
            *_listed("What was read differently:", notes),
        ]
    )


def _summary(
    folder: str, report: str, frames: dict, words: tuple[str, str] | None
) -> dict:
    """Shows the report with the start of each table."""
    files = {
        name: text
        for name, text in FILES.items()
        if name in frames or not name.endswith(".csv")
    }
    if words:
        files["predictions.csv"] += words[0]
    return {
        "files": files,
        "next": _NEXT + words[1] if words else _NOTHING + _NEXT,
        "from_file": {
            "folder": folder,
            "report": _words.lines(report),
            **{
                name.removesuffix(".csv"): _texts.table(frame)
                for name, frame in frames.items()
            },
        },
    }


# Each option is one choice of the user.
# pylint: disable-next=too-many-arguments,too-many-locals
def predict(
    source: str,
    target: str,
    *,
    new_rows: str | None,
    new_sheet: str | None,
    preset: str,
    ignore: list[str] | None,
    group: str | None,
    time: str | None,
    metric: str | None,
    sheet: str | None,
    folders: abc.Sequence[str],
    folder: str,
    said: abc.Callable[..., None],
) -> dict:
    """Learns a column from the filled rows and predicts the blank ones."""
    frame, left = _totals.complete(_files.read(source, sheet))
    (target, group, time), roles = _named(
        frame, (target, group, time), ignore or []
    )
    known, waiting, notes = _outcomes.apart(frame, target)
    notes = [*left, *notes]
    if new_rows or new_sheet:
        if len(waiting):
            notes.append(
                f"The first table has rows without an answer ({len(waiting):,})"
                ". To predict them too, run again without new_rows and "
                "new_sheet"
            )
        waiting, more = _new(new_rows or source, new_sheet, frame, target)
        notes += more
    doubts = _copies.doubt(known)
    given = known.drop(columns=list(roles))
    known[target], task, forms = _outcomes.typed(known[target])
    doubts += _outcomes.doubts(given, known[target], waiting)
    columns = _inputs(known, (target, group), roles)
    _open_rows.check_names(waiting, columns)
    said("Testing models on rows they have not seen")
    predictor = tables.TablePredictor(
        target,
        task=task,
        group=group,
        time=time,
        metric=metric,
        roles=roles,
        # A cell can name a photo or a document anywhere on this computer.
        media=tables.MediaSettings(
            folder=pathlib.Path(source).parent, only_in=folders
        ),
    )
    predictor.fit(known, preset=preset)
    said("Measuring which inputs matter")
    frames = {
        "leaderboard.csv": predictor.leaderboard(),
        "importance.csv": predictor.importance(known, repeats=2),
    }
    words = None
    if len(waiting):
        notes += _open_rows.rescaled(waiting, columns)
        with warnings.catch_warnings():
            # The report says the same as these warnings.
            warnings.filterwarnings("ignore", _new_rows.CHECK)
            added, words = _answer(predictor, waiting, known[target])
        frames["predictions.csv"] = waiting.assign(**added)
        doubts += _open_rows.doubts(known, waiting, columns)
    report = _report(predictor, doubts, [*notes, *forms])
    done = _files.save(
        folder, lambda path: _write(path, predictor, report, frames), said
    )
    return _summary(done, report, frames, words)
