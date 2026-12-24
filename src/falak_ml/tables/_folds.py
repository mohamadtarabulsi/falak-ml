# SPDX-License-Identifier: SUL-1.0
"""Splits a table so that every model is scored on rows it hasn't seen."""

import dataclasses

import numpy as np
import pandas as pd
from sklearn import model_selection

from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns
from falak_ml.tables import _encoding

Split = tuple[np.ndarray, np.ndarray]


@dataclasses.dataclass(frozen=True, eq=False)
class Fold:
    """Rows for training and testing, ready for any model.

    Attributes:
        encoder: What was learned from the training rows.
        train: Positions of the training rows.
        test: Positions of the test rows.
        inputs: Encoded training rows.
        targets: Answers of the training rows.
        held: Encoded test rows.
        checks: Answers of the test rows.
        seconds: Time that encoding took.
        weights: How much each training row counts, if not the same.
    """

    encoder: _encoding.Encoder
    train: np.ndarray
    test: np.ndarray
    inputs: pd.DataFrame
    targets: np.ndarray
    held: pd.DataFrame
    checks: np.ndarray
    seconds: float = 0.0
    weights: np.ndarray | None = None

    def without(self, name: str) -> "Fold":
        """Leaves out one input."""
        made = self.encoder.made[name]
        return dataclasses.replace(
            self,
            encoder=self.encoder.without(name),
            inputs=self.inputs.drop(columns=made),
            held=self.held.drop(columns=made),
        )


def _moments(times: pd.Series) -> pd.Series:
    """Reads dates in text, which letters would put in the wrong order."""
    texts = times.dtype == object or isinstance(times.dtype, pd.StringDtype)
    found = _columns.read_dates(times) if texts else times
    odd = times[found.isna()]
    if odd.empty:
        return found
    held = f"holds {odd.iloc[0]!r}, which is no date,"
    if _messy_text.is_blank(odd[:1]).all():
        held = "is blank"
    rows = "1 row" if len(odd) == 1 else f"{len(odd):,} rows"
    raise ValueError(
        f"Expected a time in every row. {times.name} {held} in {rows}. Write "
        "dates like 2025-01-31, and leave out rows without one"
    )


def _ordered(times: pd.Series, folds: int) -> list[Split]:
    """Trains on earlier rows only, keeping equal times together."""
    moments, codes = np.unique(times.to_numpy(), return_inverse=True)
    if len(moments) <= folds:
        raise ValueError(f"Expected more than {folds} distinct times")
    edges = np.searchsorted(
        np.cumsum(np.bincount(codes)),
        np.linspace(0, len(codes), folds + 2)[1:-1],
    )
    edges = np.unique(np.append(edges + 1, len(moments)))
    return [
        (
            np.flatnonzero(codes < start),
            np.flatnonzero((codes >= start) & (codes < end)),
        )
        for start, end in zip(edges[:-1], edges[1:])
    ]


def _taught(splits: list[Split], answers: np.ndarray, time: str) -> list[Split]:
    """Starts to test once every class that can be learned has occurred.

    Before that, no chance can be right for the classes that come later.
    """
    known = [len(np.unique(answers[train])) for train, _ in splits]
    if known[-1] < 2:
        raise ValueError(
            f"Before the latest rows by {time}, all answers are the same, so "
            "nothing can be learned for a test on later rows. Leave out time "
            "to test on random rows"
        )
    return [split for split, count in zip(splits, known) if count == known[-1]]


def _count(answers: np.ndarray, classes: bool, folds: int) -> int:
    """Uses fewer folds when a class has fewer rows than folds."""
    if classes:
        folds = min(folds, int(np.bincount(answers).min()))
    return max(2, folds)


def fewest(answers: np.ndarray, groups: pd.Series) -> int:
    """Counts the groups of the class that occurs in the fewest groups."""
    pairs = pd.DataFrame({"answer": answers, "group": groups.to_numpy()})
    return int(pairs.drop_duplicates()["answer"].value_counts().min())


def separable(
    numbers: np.ndarray, answers: np.ndarray | None, folds: int
) -> bool:
    """Tells whether groups are small and many enough for several tests.

    Args:
        numbers: Group of each row, from 0 up without gaps.
        answers: Class of each row, or nothing for numbers.
        folds: Number of test blocks.
    """
    sizes = np.bincount(numbers)
    if len(sizes) < 2 * folds or sizes.max() > len(numbers) / 2:
        return False
    return answers is None or fewest(answers, pd.Series(numbers)) > 1


def _copied(
    answers: np.ndarray, classes: bool, folds: int, copies: np.ndarray
) -> list[Split]:
    """Splits one row of each set of copies, and lets the others follow."""
    first = np.unique(copies, return_index=True)[1]
    splits = []
    for _, test in split(answers[first], classes, folds):
        held = np.isin(copies, test)
        splits.append((np.flatnonzero(~held), np.flatnonzero(held)))
    return splits


def _grouped(
    answers: np.ndarray, classes: bool, folds: int, groups: pd.Series
) -> list[Split]:
    """Keeps rows of a group on one side of each split."""
    if groups.isna().any() or groups.nunique() < folds:
        raise ValueError(f"Expected at least {folds} groups without gaps")
    rows = np.zeros(len(answers))
    if not classes:
        return list(
            model_selection.GroupKFold(folds).split(rows, groups=groups)
        )
    # Every class should be in training and in tests, if it can be.
    few = fewest(answers, groups)
    folds = min(folds, few) if few > 1 else folds
    kind = model_selection.StratifiedGroupKFold(folds)
    return list(kind.split(rows, answers, groups))


def split(
    answers: np.ndarray,
    classes: bool,
    folds: int,
    groups: pd.Series | None = None,
    times: pd.Series | None = None,
    copies: np.ndarray | None = None,
) -> list[Split]:
    """Returns training and test positions for each fold.

    Args:
        answers: Encoded answers in row order.
        classes: Whether answers are class positions.
        folds: Number of test blocks.
        groups: Rows with the same value stay on one side of each split.
        times: Tests use only rows later than the training rows.
        copies: The same number, from 0 up, for equal rows with one answer.
            They stay on one side of each split.

    Raises:
        ValueError: If there are too few rows, groups or times.
    """
    if times is not None:
        if groups is not None:
            raise ValueError("Choose either group or time")
        splits = _ordered(_moments(times), folds)
        return _taught(splits, answers, times.name) if classes else splits
    if groups is not None:
        return _grouped(answers, classes, folds, groups)
    if len(answers) < folds:
        raise ValueError(
            f"Only {len(answers)} rows have an answer. That is too few to "
            "learn from and test. Collect more of them first"
        )
    if copies is not None:
        return _copied(answers, classes, folds, copies)
    folds = _count(answers, classes, folds)
    kind = model_selection.StratifiedKFold if classes else model_selection.KFold
    splitter = kind(folds, shuffle=True, random_state=0)
    return list(splitter.split(np.zeros(len(answers)), answers))
