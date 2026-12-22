# SPDX-License-Identifier: SUL-1.0
"""Predicts one column of a table without dates."""

from collections import abc
import pathlib

import numpy as np
import pandas as pd

from falak_ml import tables
from falak_ml.assistant import _files
from falak_ml.assistant import _open_rows
from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns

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
    "ask for the rows to predict, which can be in another table. "
)
# The word "none" can be an answer, such as a product without a defect.
# pylint: disable-next=protected-access
_OPEN = {*_messy_text._BLANK, *"–—", "#n/a", "n.a."} - {"none"}
_FEWEST = 20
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


def _apart(
    frame: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    """Separates rows with an answer from rows that wait for one.

    Returns:
        Both kinds of rows, and a note on marks such as ? for no answer.
    """
    if target not in frame:
        raise ValueError(f"No column {target!r} in {list(frame)}")
    text = frame[target].astype(str).str.strip().mask(frame[target].isna(), "")
    # Beside +, as in the result of a blood test, - is an answer.
    marks = _OPEN.difference("-–—") if text.eq("+").any() else _OPEN
    waits = text.str.lower().isin(marks)
    if (~waits).sum() < _FEWEST:
        raise ValueError(
            f"Only {(~waits).sum()} rows have a value in {target!r}. At least "
            f"{_FEWEST} are needed to learn from"
        )
    marked, note = text[waits & text.ne("")], None
    if len(marked):
        used = " or ".join(marked.unique())
        note = (
            f"In {len(marked):,} of {len(frame):,} rows, {target} is {used}, "
            "which counts as no answer. If it is an answer, replace it by "
            "another word"
        )
    known, waiting = (
        frame[rows].reset_index(drop=True) for rows in (~waits, waits)
    )
    return known, waiting.drop(columns=target), note


def _new(
    source: str, sheet: str | None, frame: pd.DataFrame, target: str
) -> pd.DataFrame:
    """Opens the rows to predict and refuses those of the training table."""
    rows = _files.read(source, sheet)
    if rows.equals(frame):
        sheets = _files.sheets(source)
        other = f" or, in new_sheet, another of {sheets}" if sheets else ""
        raise ValueError(
            "The rows to predict are the same as the rows of file. Leave out "
            f"new_rows and new_sheet to fill the blanks in {target!r}, or name "
            f"another table{other}"
        )
    return rows.drop(columns=target, errors="ignore")


def _named(answers: pd.Series) -> pd.Series:
    """Keeps answers as text, which must repeat to be learned from."""
    names = answers.astype(str).str.strip()
    counts = names.value_counts()
    if counts.iat[-1] < 2:
        odd = _columns.read_numbers(names).isna() | names.str.match(r"0\d")
        raise ValueError(
            "Answers must be numbers, or words that are in at least two rows "
            f"each. {names.name} holds {_words.plain(names[odd.idxmax()])!r}, "
            "which is not read as a number, and "
            f"{_words.plain(counts.index[-1])!r}, which is in one row only. "
            "Ask the user to correct or clear such cells, and to write dates "
            "as a number of days"
        )
    # Categories stay words, also where some of them are digits.
    return names.astype("category")


def _typed(answers: pd.Series) -> tuple[pd.Series, str | None, str | None]:
    """Reads the answers as numbers if every one of them is a number.

    Returns:
        The answers, the task if it is clear from amounts such as $1,250, and
        a note if the format of the numbers was a guess.
    """
    # Some files give 1.0 instead of 1 if another cell is blank.
    answers = _messy_text.whole(answers)
    plain = _columns.convert(answers.to_frame()).iloc[:, 0]
    if pd.api.types.is_numeric_dtype(plain) and plain.notna().all():
        return plain, None, None
    if _messy_text.looks_numeric(answers):
        amounts, _, note = _messy_text.numbers(answers)
        # A few amounts, such as 5% and 19%, are a choice between them.
        few = amounts.nunique() < max(3, min(20, len(amounts) / 20))
        if amounts.notna().all() and not few:
            return amounts, "regression", note
    return _named(answers), None, None


def _chances(
    predictor: tables.TablePredictor, rows: pd.DataFrame, point: pd.Series
) -> tuple[dict, tuple[str, str]]:
    """Names each chance by its answer, or says that it is of the prediction."""
    chances = predictor.predict_chances(rows)
    if chances.shape[1] <= _MOST_CHANCES:
        names = [f"chance of {_words.plain(label, 60)}" for label in chances]
        return dict(zip(names, chances.to_numpy().T)), _EACH
    # A rare class can be named although another one is likelier.
    places = np.arange(len(rows)), chances.columns.get_indexer(point)
    return {_RIGHT: chances.to_numpy()[places]}, _ONE


def _answer(
    predictor: tables.TablePredictor, rows: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, tuple[str, str]]:
    """Adds the prediction with its range or the chances to new rows.

    Returns:
        The rows, and what to say about the file and about using it.
    """
    # Answers show 80 letters of a name, which must include what is added.
    name = _words.plain(target, 60)
    point = predictor.predict(rows)
    added = {f"predicted {name}": point}
    try:
        bounds = predictor.predict_range(rows, level=_LEVEL)
        added[f"{name} low"] = bounds["lower"]
        added[f"{name} high"] = bounds["upper"]
        words = _RANGE
    except ValueError:  # Classes have chances instead of a range.
        chances, words = _chances(predictor, rows, point)
        added |= chances
    while set(rows).intersection(added):
        added = {f"new {label}": values for label, values in added.items()}
    return rows.assign(**added), words


def _write(folder: pathlib.Path, predictor, texts: str, frames: dict) -> None:
    """Fills a new folder and never follows a link that is already in it."""
    folder.mkdir(parents=True)
    for name, frame in frames.items():
        frame.to_csv(folder / name, index=False, mode="x")
    with (folder / "report.txt").open("x", encoding="utf-8") as stream:
        stream.write(texts + "\n")
    predictor.save(folder / "model.falak")


def _listed(title: str, notes: abc.Iterable[str | None]) -> list[str]:
    """Writes a part of the report, unless there is nothing to say."""
    lines = [f"- {note}" for note in notes if note]
    return ["\n".join([title, *lines])] if lines else []


def _report(
    predictor: tables.TablePredictor,
    doubts: abc.Iterable[str | None],
    notes: abc.Iterable[str | None],
) -> str:
    """Adds doubts about the score, and how the answers were read."""
    score, *more = predictor.report().split("\n\n")
    return "\n\n".join(
        [
            score,
            *_listed("Please check:", doubts),
            *more,
            *_listed("Answers read differently:", notes),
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
    frame = _files.read(source, sheet)
    target, group, time = (
        name and _words.match(name, frame) for name in (target, group, time)
    )
    known, waiting, marks = _apart(frame, target)
    if new_rows or new_sheet:
        waiting = _new(new_rows or source, new_sheet, frame, target)
    known[target], task, form = _typed(known[target])
    said("Testing models on rows they have not seen")
    predictor = tables.TablePredictor(
        target,
        task=task,
        group=group,
        time=time,
        metric=metric,
        roles={_words.match(name, frame): "ignored" for name in ignore or ()},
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
    words, doubts = None, []
    if len(waiting):
        frames["predictions.csv"], words = _answer(predictor, waiting, target)
        doubts = _open_rows.doubts(known, waiting, predictor.columns())
    report = _report(predictor, doubts, [marks, form])
    done = _files.save(
        folder, lambda path: _write(path, predictor, report, frames), said
    )
    return _summary(done, report, frames, words)
