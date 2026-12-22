# SPDX-License-Identifier: SUL-1.0
"""Checks how good the answers are, on average and where it matters."""

import datetime

import numpy as np
import pandas as pd

from falak_ml import dataset
from falak_ml import monitoring
from falak_ml.checks import _case
from falak_ml.checks import _evidence
from falak_ml.checks import _registry
from falak_ml.forecast import _messy_text
from falak_ml.forecast import loss_tests
from falak_ml.forecast._past_words import listed, plural
from falak_ml.tables import _columns

_LUCK = 0.05
_RARE = 0.01
_SMALL = 0.05
FEWEST = 30
_MOST_GROUPS = 12
_RECENT = 0.2
_FEWEST_DATES = 20
_WORSE = 0.1
_DRIFT = 0.2


def answers(case: _case.TableCase) -> _registry.Finding:
    """Counts rows without a usable answer."""
    count = len(case.data)
    bad = count - len(case.rows)
    rows = plural(count, "row")
    if not bad:
        return _registry.passed(f"All {rows} have one.")
    kind = "chances that add up to 1" if case.labels else "a number"
    return _registry.failed(
        f"{bad:,} of {rows} don't have {kind}.",
        "Look at those rows first. The other checks leave them out.",
    )


def baseline(case: _case.TableCase) -> _registry.Finding:
    """Compares the losses with those of the best constant answer."""
    rows = plural(len(case.rows), "row")
    if len(case.rows) < FEWEST:
        return _registry.unknown(
            f"{rows} are too few to compare.",
            f"Test on {FEWEST} or more rows.",
        )
    clusters = case.clusters(case.rows)
    chances = [
        _evidence.mean(score.guess - score.model, clusters).above()
        for score in case.scores
    ]
    best = case.score
    side = "lower" if best.gain >= 0 else "higher"
    finding = (
        f"Its {best.name} is {abs(best.gain):.0%} {side} than always "
        f"answering {best.words}, over {rows}"
    )
    if min(loss_tests.holm(np.array(chances))) < _LUCK:
        return _registry.passed(f"{finding}.")
    if best.gain > _SMALL:
        return _registry.unknown(
            f"{finding}. That could be luck.", "Test on more rows."
        )
    return _registry.failed(
        f"{finding}.",
        "Use the simple answer until the model beats it.",
    )


def _candidates(case: _case.TableCase) -> dict[str, pd.Series]:
    """Chooses the columns whose groups are worth a look."""
    if case.settings.group:
        found = {}
        for name in case.settings.group:
            values = case.data[name].iloc[case.rows]
            if values.nunique() > _MOST_GROUPS:
                values = _binned(values)
            found[name] = values
        return found
    others = [name for name in case.data if name != case.target]
    roles = _columns.inspect(case.data[others], {})
    return {
        item.name: case.data[item.name].iloc[case.rows]
        for item in roles
        if item.role == "category"
        and case.data[item.name].nunique() <= _MOST_GROUPS
    }


def _binned(values: pd.Series) -> pd.Series:
    """Splits numbers and dates into four parts of equal size."""
    if pd.api.types.is_numeric_dtype(values):
        return _messy_text.written(pd.qcut(values, 4, duplicates="drop"))
    try:
        dates = _case.as_dates(values)
    except (TypeError, ValueError):
        return values
    return _messy_text.written(pd.qcut(dates, 4, duplicates="drop"))


def groups(case: _case.TableCase) -> _registry.Finding:
    """Looks for groups in which the model is no better than a guess."""
    named = _candidates(case)
    if not named:
        return _registry.unknown(
            "No column with a few groups was found.",
            'Name one with group="region", or a list of columns.',
        )
    score = case.score
    return compare(
        score.name, score.model, score.guess, named, case.clusters(case.rows)
    )


def compare(
    loss: str,
    model: np.ndarray,
    guess: np.ndarray,
    named: dict[str, pd.Series],
    clusters: list[np.ndarray],
    fewest: int = FEWEST,
) -> _registry.Finding:
    """Compares a model with a guess in every group.

    A group is lost if it clearly gets less than half of the usual gain, or
    than 5% if the model does better than that.

    Args:
        loss: What the losses measure.
        model: Loss of the model in each row.
        guess: Loss of the guess in each row.
        named: Group of each row, for each way to group them.
        clusters: Ways to group rows that go together.
        fewest: Rows that a group needs to count.
    """
    gain = _gain(model, guess)
    if gain <= 0:
        return _registry.unknown(
            "The model doesn't beat a guess overall.",
            "Solve that first, then look at groups.",
        )
    gaps = guess * (1 - min(_SMALL, gain / 2)) - model
    found, small = [], 0
    for name, values in named.items():
        places = values.groupby(values.to_numpy(), observed=True).indices
        for level, rows in places.items():
            if len(rows) < fewest:
                small += 1
                continue
            seen = _evidence.mean(gaps[rows], [item[rows] for item in clusters])
            gain = _gain(model[rows], guess[rows])
            found.append((f"{name} {level}", len(rows), gain, seen.below()))
    if not found:
        return _registry.unknown(
            f"Every group has fewer than {fewest} rows.",
            "Test on more rows, or name a column with larger groups.",
        )
    left = plural(small, "group")
    note = f" {left} with under {fewest} rows left out."
    return _lost(found, note if small else "", loss)


def _gain(model: np.ndarray, guess: np.ndarray) -> float:
    """Returns the share of the guess's loss that the model removes."""
    return _case.Score("", model, guess, "").gain


def _lost(found: list[tuple], note: str, loss: str) -> _registry.Finding:
    """Words the groups where the model fails."""
    adjusted = loss_tests.holm(np.array([item[-1] for item in found]))
    found = [
        (name, plural(count, "row"), gain, chance < _LUCK)
        for (name, count, gain, _), chance in zip(found, adjusted)
    ]
    found.sort(key=lambda item: item[2])
    lost = [item for item in found if item[-1]]
    if lost:
        text = listed(
            [
                f"{name} ({rows}, {_against(gain)})"
                for name, rows, gain, _ in lost[:3]
            ]
            + ([f"{len(lost) - 3} more"] if len(lost) > 3 else [])
        )
        return _registry.failed(
            f"Compared with a guess, its {loss} is no real help in {text}."
            f"{note}",
            "Don't use it there, or train it on more rows of these groups.",
        )
    name, _, gain, _ = found[0]
    count = plural(len(found), "group")
    return _registry.passed(
        f"None of {count} clearly falls behind. In the "
        f"weakest, {name}, its {loss} is {_against(gain)} than that of a "
        f"guess.{note}"
    )


def _against(gain: float) -> str:
    """Writes a gain as 12% lower or 3% higher."""
    side = "lower" if gain >= 0 else "higher"
    return f"{abs(gain):.0%} {side}"


def _drifted(case: _case.TableCase, early, late) -> str:
    """Names the inputs whose values moved most."""
    names = [
        name
        for name in case.inputs
        if pd.api.types.is_numeric_dtype(case.data[name])
        and not pd.api.types.is_bool_dtype(case.data[name])
    ]
    if not names:
        return ""
    values = case.data[names].astype(float)
    values = values.replace([np.inf, -np.inf], np.nan)
    values = values.fillna(values.iloc[early].median()).fillna(0)

    def part(rows: np.ndarray) -> dataset.Dataset:
        """Puts some rows in date order for monitoring."""
        rows = rows[np.argsort(case.moments.iloc[rows], kind="stable")]
        moments = pd.DatetimeIndex(case.moments.iloc[rows], tz="UTC")
        times = tuple(moments.to_pydatetime())
        known = tuple(
            item - datetime.timedelta(microseconds=1) for item in times
        )
        return dataset.Dataset(
            times,
            known,
            (),
            tuple(map(str, names)),
            None,
            values.iloc[rows].to_numpy(),
            None,
        )

    report = monitoring.compare(
        monitoring.snapshot(part(early), task="regression"),
        part(late),
        thresholds=monitoring.Thresholds(max_drift=_DRIFT),
    )
    moved = sorted(report.feature_drift, key=lambda pair: -pair[1])
    moved = [name for name, gap in moved if gap > _DRIFT][:3]
    if not moved:
        return " No input changed much."
    return f" The inputs that changed most are {listed(moved)}."


def latest(case: _case.TableCase) -> _registry.Finding:
    """Compares the latest fifth of the dates with the ones before."""
    if case.moments is None:
        return _registry.unknown(
            "No date column was named.", 'Name it with time="date".'
        )
    moments = case.moments.iloc[case.rows].to_numpy()
    dates = np.unique(moments)
    start = dates[-max(1, int(len(dates) * _RECENT))]
    late = moments >= start
    if len(dates) < _FEWEST_DATES or min(late.sum(), (~late).sum()) < FEWEST:
        counts = plural(len(dates), "date"), plural(len(late), "row")
        return _registry.unknown(
            f"{listed(counts)} are too few to compare.",
            f"Test on {_FEWEST_DATES} or more dates.",
        )
    score = case.score
    gap = _evidence.difference(score.model, late, case.clusters(case.rows))
    before = score.model[~late].mean()
    change = gap.value / before if before > 0 else np.sign(gap.value)
    side = "higher" if gap.value > 0 else "lower"
    finding = (
        f"Its {score.name} is {abs(change):.0%} {side} from "
        f"{pd.Timestamp(start).date()} on than before"
    )
    chance = gap.above()
    if change <= _WORSE or chance >= _LUCK:
        return _registry.passed(f"{finding}, no clear step back.")
    if chance >= _RARE:
        return _registry.unknown(
            f"{finding}. That could be luck.",
            "Check again when more rows have come in.",
        )
    return _registry.failed(
        f"{finding}.{_drifted(case, case.rows[~late], case.rows[late])}",
        "Find out what changed, and train again on recent rows.",
    )
