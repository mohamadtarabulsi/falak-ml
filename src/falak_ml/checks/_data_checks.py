# SPDX-License-Identifier: SUL-1.0
"""Checks whether the test itself can be trusted."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import neighbors

from falak_ml.checks import _case
from falak_ml.checks import _registry
from falak_ml.forecast._past_words import listed, plural
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _table_leaks

_FEWEST = 100
_MOST = 2000
# Rows count as near copies if they are closer to a training row than all but
# a twentieth of the training rows are to each other.
_NEAR = 0.05
_LUCK = 1e-3
_FEW = 0.01


def _encoded(frames: list[pd.DataFrame]) -> list[pd.DataFrame] | None:
    """Turns raw inputs into numbers in the same way for every table."""
    whole = pd.concat(frames, ignore_index=True)
    whole.columns = whole.columns.map(str)
    try:
        roles = _columns.inspect(whole, {})
    except ValueError:  # No input varies.
        return None
    changed = _encoding.Encoder(roles).fit(whole).transform(whole)
    ends = np.cumsum([len(frame) for frame in frames])[:-1]
    return [
        changed.iloc[rows].reset_index(drop=True)
        for rows in np.split(np.arange(len(changed)), ends)
    ]


def leaks(case: _case.TableCase) -> _registry.Finding:
    """Looks for inputs that hold the answer on their own."""
    count = len(case.data)
    if count < _FEWEST:
        rows = plural(count, "row")
        return _registry.unknown(
            f"{rows} are too few to tell.",
            f"Test on {_FEWEST} or more rows.",
        )
    encoded = _encoded([case.data[list(case.inputs)]])
    if encoded is None:
        return _registry.unknown(
            "Every input has the same value in every row.",
            "Test on rows that differ.",
        )
    kind = _answers.Answers(case.task, "", case.labels)
    found = _table_leaks.scan(encoded[0], case.actual, kind)
    if found.empty:
        inputs = plural(len(case.inputs), "input")
        return _registry.passed(f"None of {inputs} does on its own.")
    names = listed(map(repr, found["input"]))
    return _registry.failed(
        f"{names} almost gives {case.target!r} away without any other input.",
        "Ask when this input is filled in. If that is after the answer, "
        "train without it.",
    )


def _copies(rows: pd.DataFrame, others: pd.DataFrame) -> np.ndarray:
    """Marks rows whose inputs also occur in another table."""
    marks = [
        pd.util.hash_pandas_object(frame, index=False).to_numpy()
        for frame in (rows, others)
    ]
    return np.isin(*marks)


def _places(frames: list[pd.DataFrame]) -> list[np.ndarray]:
    """Puts rows into a space where one usual difference is one step."""
    whole = pd.concat(frames, ignore_index=True)
    columns = []
    for name in whole:
        values = whole[name]
        if isinstance(values.dtype, pd.CategoricalDtype):
            # Two rows with different categories are one step apart.
            columns.append(pd.get_dummies(values).to_numpy(float) / np.sqrt(2))
            continue
        spread = values.std() or 1.0
        scaled = (values - values.mean()) / (spread if spread > 0 else 1.0)
        # Gaps match gaps and are far from everything else.
        columns.append(scaled.fillna(-5).to_numpy(float)[:, None])
    joined = np.column_stack(columns)
    ends = np.cumsum([len(frame) for frame in frames])[:-1]
    return np.split(joined, ends)


def _some(count: int, seed: int) -> np.ndarray:
    """Draws at most 2,000 row positions."""
    order = np.random.default_rng(seed).permutation(count)
    return np.sort(order[:_MOST])


def _near(tested: np.ndarray, trained: np.ndarray) -> np.ndarray:
    """Marks tested rows that are unusually close to a training row."""
    index = neighbors.NearestNeighbors().fit(trained)
    own = _some(len(trained), 1)
    usual = index.kneighbors(trained[own], 2)[0][:, 1]
    # Exact copies are counted elsewhere, so they don't set the scale.
    usual = usual[usual > 0]
    if len(usual) == 0:
        return np.zeros(len(tested), dtype=bool)
    return index.kneighbors(tested, 1)[0][:, 0] < np.quantile(usual, _NEAR)


def _too_many(marks: np.ndarray, usual: float, extra: float) -> bool:
    """Tests whether more rows are copies than chance explains."""
    count, total = int(marks.sum()), len(marks)
    if count / total <= usual + extra:
        return False
    return stats.binom.sf(count - 1, total, min(usual, 1.0)) < _LUCK


def _repeated(case: _case.TableCase) -> str | None:
    """Looks for tested rows that were in the training data."""
    names = list(case.inputs)
    frames = _encoded([case.data[names], case.training[names]])
    if frames is None:
        return None
    tested, trained = frames
    own = trained.duplicated(keep=False).mean()
    same = _copies(tested, trained)
    if _too_many(same, max(own, 1 / len(trained)), _FEW):
        count = plural(int(same.sum()), "tested row")
        return (
            f"{count} ({same.mean():.0%}) have the same inputs as a "
            "training row"
        )
    rows = _some(len(tested), 0)
    places = _places([tested.iloc[rows], trained])
    near = _near(places[0], places[1]) & ~same[rows]
    if _too_many(near, _NEAR, _NEAR):
        return (
            f"{near.mean():.0%} of the tested rows are almost the same as a "
            "training row"
        )
    return None


def _early(case: _case.TableCase) -> str | None:
    """Looks for tested rows from the training period."""
    name = case.settings.time
    if name is None or name not in case.training:
        return None
    end = _case.as_dates(case.training[name]).max()
    share = float((case.moments <= end).mean())
    if share == 0:
        return None
    return (
        f"{share:.0%} of the tested rows are dated on or before {end.date()}, "
        "the last training date"
    )


def _shared(case: _case.TableCase) -> str | None:
    """Looks for customers or other things in both tables."""
    name = case.settings.key
    if name is None or name not in case.training:
        return None
    if case.settings.time in case.training and _early(case) is None:
        # Known customers at later dates are what the model is for.
        return None
    share = float(case.data[name].isin(case.training[name]).mean())
    if share <= _FEW:
        return None
    return (
        f"{share:.0%} of the tested rows are about a {name} that is also in "
        "the training data"
    )


def seen(case: _case.TableCase) -> _registry.Finding:
    """Looks for tested rows that the model learned from."""
    if case.training is None:
        return _registry.unknown(
            "The training data is not known.",
            "Pass it with training=... to look for rows in both.",
        )
    missing = [name for name in case.inputs if name not in case.training]
    if missing:
        return _registry.unknown(
            f"The training data has no column {listed(map(repr, missing))}.",
            "Pass the table that the model was trained on.",
        )
    found = [
        item for item in (_repeated(case), _early(case), _shared(case)) if item
    ]
    if not found:
        return _registry.passed("No sign of tested rows in the training data.")
    signs = ". ".join(found)
    return _registry.failed(
        f"{signs}.",
        "Test on rows that the model has never seen: later dates, or "
        "customers that are not in the training data.",
    )
