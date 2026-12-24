# SPDX-License-Identifier: SUL-1.0
"""Tells within seconds how well each column follows from the others."""

from collections import abc
import time

import numpy as np
import pandas as pd
from sklearn import ensemble

from falak_ml.forecast import data as sources
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _spellings

_TREES = 40
_FEWEST_ROWS = 30
# More kinds of words than this are names, not answers.
_MOST_KINDS = 30
# Reading text from this many rows takes about a second.
_MOST_READ = 50_000
# Trees tell gaps from every number by this value.
_GAP = -1e9
_LARGEST = 1e37
_READ = ("number", "date", "category")
_NO_ANSWER = {
    "date": "holds dates",
    "text": "holds sentences",
    "document": "holds documents",
    "image": "holds photos",
}


def _block(item: _columns.Column, frame: pd.DataFrame) -> np.ndarray:
    """Turns one input into numbers without gaps."""
    encoder = _encoding.Encoder((item,)).fit(frame)
    made = encoder.transform(frame)
    numbers = [
        (
            made[name].cat.codes
            if isinstance(made[name].dtype, pd.CategoricalDtype)
            else made[name]
        )
        for name in made
    ]
    block = np.column_stack([np.asarray(part, float) for part in numbers])
    return np.nan_to_num(np.clip(block, -_LARGEST, _LARGEST), nan=_GAP)


def _known(values: pd.Series) -> tuple[np.ndarray, pd.Series]:
    """Returns the rows whose answer can be learned and tested."""
    rows = _answers.given(values)
    kept = _spellings.merge(values.iloc[rows])[0]
    if pd.api.types.is_numeric_dtype(kept) and kept.nunique() > 2:
        usable = np.isfinite(kept.to_numpy(float))
    else:
        # An answer that is there only once can't be both.
        usable = kept.duplicated(keep=False).to_numpy()
    return rows[usable], kept[usable]


def _forest(classes: bool) -> ensemble.BaseEnsemble:
    kind = (
        ensemble.ExtraTreesClassifier
        if classes
        else ensemble.ExtraTreesRegressor
    )
    return kind(
        _TREES,
        min_samples_leaf=3,
        max_features=1.0,
        bootstrap=True,
        oob_score=True,
        n_jobs=-1,
        random_state=0,
    )


def _numbers(inputs: np.ndarray, answers: np.ndarray) -> np.ndarray:
    """Predicts numbers by their rank, so that a few huge ones don't count."""
    ordered = np.sort(answers)
    first = np.searchsorted(ordered, answers)
    ranks = (first + np.searchsorted(ordered, answers, side="right") - 1) / 2
    model = _forest(False).fit(inputs, ranks)
    return np.interp(model.oob_prediction_, np.arange(len(ordered)), ordered)


def _judged(inputs: np.ndarray, answers, codes: np.ndarray) -> dict:
    """Compares a forest with a guess, each tree on rows it hasn't seen."""
    if not answers.classes:
        guess = np.abs(codes - np.median(codes)).mean()
        error = np.abs(codes - _numbers(inputs, codes)).mean()
        return _row("number", error, guess, 1 - error / guess)
    model = _forest(True).fit(inputs, codes)
    chances = np.nan_to_num(model.oob_decision_function_)
    shares, right = np.array(answers.shares), np.eye(len(answers.labels))[codes]
    missed = np.square(chances - right).sum()
    return _row(
        "class",
        (chances.argmax(axis=1) != codes).mean(),
        1 - shares.max(),
        1 - missed / np.square(shares - right).sum(),
    )


def _row(kind="", error=np.nan, guess=np.nan, better=np.nan, note="") -> dict:
    return {
        "kind": kind,
        "error": float(error),
        "simple_guess": float(guess),
        "better": float(better),
        "note": note,
    }


def _tried(item, values: pd.Series, others: list[np.ndarray]) -> dict:
    """Tries one column, or says why it can't be an answer."""
    if item.role in _NO_ANSWER or item.role == "ignored":
        return _row(note=_NO_ANSWER.get(item.role, item.note))
    if not others:
        return _row(note="no other column can explain it")
    rows, kept = _known(values)
    if len(rows) < _FEWEST_ROWS or kept.nunique() < 2:
        return _row(note="has too few answers")
    if not pd.api.types.is_numeric_dtype(kept) and kept.nunique() > _MOST_KINDS:
        return _row(note=f"holds {kept.nunique():,} different words")
    answers = _answers.Answers.prepare(kept, None, None)
    return _judged(np.hstack(others)[rows], answers, answers.encode(kept))


def _blocks(items: abc.Iterable, frame: pd.DataFrame) -> dict:
    """Turns every input that a tree can read into numbers."""
    return {
        item.name: _block(item, frame) for item in items if item.role in _READ
    }


def _some(frame: pd.DataFrame, names: list, rows: int) -> pd.DataFrame:
    """Reads numbers from text and picks rows at random."""
    if missing := [name for name in names if name not in frame]:
        raise ValueError(f"Missing columns: {missing}")
    if len(frame) > _MOST_READ:
        frame = frame.sample(_MOST_READ, random_state=0)
    frame = _columns.convert(frame, names)
    if len(frame) > rows:
        frame = frame.sample(rows, random_state=0).reset_index(drop=True)
    return frame


def try_columns(
    data: sources.DataSource,
    columns: abc.Iterable[str] | None = None,
    *,
    rows: int = 2000,
    seconds: float = 60.0,
) -> pd.DataFrame:
    """Predicts every column from the others with one small, quick model.

    The scores are a first look. TablePredictor compares several models on
    every row and checks for columns that give the answer away.

    Args:
        data: Table or file with one row per case.
        columns: Columns to try, the most important first. All by default.
        rows: Most rows to learn from, picked at random.
        seconds: Columns that it doesn't get to in this time are left out.

    Returns:
        A row per column. kind is number or class. error is the average
        distance from the right number, or the share of rows with the wrong
        class, on rows that a tree hasn't seen. simple_guess is the same for
        always guessing the median or the most common class. better is the
        share of its error that the model avoids, and also counts how sure it
        was of a class. note says why a column has no scores.

    Raises:
        ValueError: If a column isn't in the table, or no column varies.
    """
    frame = sources.read_data(data).reset_index(drop=True)
    names = list(frame) if columns is None else list(columns)
    frame = _some(frame, names, rows)
    items = {item.name: item for item in _columns.inspect(frame, {})}
    blocks = _blocks(items.values(), frame)
    end, found = time.monotonic() + seconds, []
    for name in names:
        if found and time.monotonic() > end:
            found.append(_row(note="not tried, as the time was over"))
            continue
        others = [block for other, block in blocks.items() if other != name]
        found.append(_tried(items[name], frame[name], others))
    return pd.DataFrame({"column": names, **pd.DataFrame(found)})
