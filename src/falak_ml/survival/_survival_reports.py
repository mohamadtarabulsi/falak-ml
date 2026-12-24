# SPDX-License-Identifier: SUL-1.0
"""Checks predicted chances against what happened and puts it in words."""

import numpy as np
import pandas as pd

from falak_ml.survival import _curves
from falak_ml.survival import _scores
from falak_ml.survival import _wording
from falak_ml.survival import catalog

_SHOWN = 3
_FEW_EVENTS = 50
_GROUPS = 5


def nice(value: float) -> float:
    """Rounds to two digits, downwards, to keep times within the data."""
    if value <= 0:
        return value
    size = 10.0 ** (np.floor(np.log10(value)) - 1)
    return float(f"{np.floor(value / size + 1e-9) * size:.2g}")


def usual_times(last: float) -> list[float]:
    """Returns round times at a quarter, half and all of the tested time."""
    return sorted({nice(last * share) for share in (0.25, 0.5, 1)})


def calibration(
    rows: np.ndarray,
    outcome: _scores.Outcome,
    curves: np.ndarray,
    times: list[float],
    groups: int,
) -> pd.DataFrame:
    """Compares predicted chances with the share for which it happened.

    Rows are split into groups of equal size by their predicted chance. The
    Kaplan-Meier curve of each group accounts for rows still running.
    """
    lines = []
    for time in times:
        chances = 1 - _curves.interpolate(
            outcome.times, curves, np.full(len(rows), time)
        )
        order = np.argsort(chances, kind="stable")
        for group, chosen in enumerate(np.array_split(order, groups), start=1):
            share = _curves.kaplan_meier(rows[chosen], np.array([time]))[0]
            lines.append(
                {
                    "time": time,
                    "group": group,
                    "rows": len(chosen),
                    "predicted": float(chances[chosen].mean()),
                    "happened": 1 - float(share),
                }
            )
    return pd.DataFrame(lines)


def _result(fitted) -> list[str]:
    """Compares the chosen models with one curve for everyone."""
    board = fitted.board.set_index("model")
    same = board.loc[catalog.BASELINE]
    best = board.drop(index=catalog.BASELINE).iloc[0]
    gain = 1 - best.brier / same.brier
    found = f"{best.brier:.4f} against {same.brier:.4f}"
    if gain <= 0:
        return [
            f"The best choice, {best.name}, does not beat giving every row "
            f"the same curve: integrated Brier score {found}.",
            "Don't use it. The inputs don't explain the timing.",
        ]
    return [
        f"The best choice, {best.name}, beats giving every row the same "
        f"curve: integrated Brier score {found}, {gain:.0%} less error.",
        "Of two rows, it names the one where it happens first "
        f"{best.concordance:.0%} of the time. Guessing gets 50%.",
    ]


def _trust(fitted, words: _wording.Words) -> list[str]:
    """Shows whether the chances hold for rows at high and low risk."""
    table = calibration(
        fitted.rows, fitted.outcome, fitted.curves, [fitted.middle], _GROUPS
    )
    low, high = table.iloc[0], table.iloc[-1]
    return [
        f"By {words.time(fitted.middle)}, the riskiest fifth of the rows had a "
        f"predicted chance of {high.predicted:.0%}, and it happened in "
        f"{high.happened:.0%}. For the safest fifth, it was "
        f"{low.predicted:.0%} and {low.happened:.0%}."
    ]


def _limits(fitted, words: _wording.Words) -> list[str]:
    """States what the scores cover and where the data end."""
    rows, tested = len(fitted.rows), fitted.outcome.times[-1]
    lines = [f"Scores come from {rows:,} rows no model was trained on."]
    if fitted.ordered:
        lines = [
            f"Scores come from {rows:,} rows that started later than those "
            "each model was trained on."
        ]
    lines.append(
        f"Curves were tested up to {words.time(tested)}. The longest any row "
        f"was watched is {words.time(fitted.grid[-1])}."
    )
    if fitted.total[1] < _FEW_EVENTS:
        lines.append(
            f"It happened only {fitted.total[1]} times, so every number here "
            "is rough."
        )
    return lines


def _doubts(fitted) -> list[str]:
    """Names the inputs that may only have been known afterwards."""
    if not fitted.doubts:
        return []
    return [
        "",
        "Check this before you use it:",
        *(f"- {doubt}" for doubt in fitted.doubts),
        "Leave such a column out if it wasn't known when the time started.",
    ]


def _value(value) -> str:
    """Writes a number, a date or a category."""
    if isinstance(value, pd.Timestamp):
        return f"{value:%Y-%m-%d}"
    if isinstance(value, (float, np.floating)):
        return _wording.write(value)
    return str(value)


def _reasons(fitted, words: _wording.Words) -> list[str]:
    """Names the inputs that move the chance most."""
    ranked = fitted.importance
    helpful = ranked.loc[ranked["lowest"] > 0, "input"]
    table = fitted.effects[fitted.effects["input"].isin(helpful)]
    if table.empty:
        return []
    lines = ["", f"Biggest risk factors, by {words.time(fitted.middle)}:"]
    for item in table.head(_SHOWN).itertuples():
        lines.append(
            f"- {item.input}: {item.chance_at_riskiest:.0%} at "
            f"{_value(item.riskiest)}, {item.chance_at_safest:.0%} at "
            f"{_value(item.safest)}"
        )
    return lines


def _notes(fitted) -> list[str]:
    """Lists every automatic change."""
    lines = []
    noted = [item for item in fitted.columns if item.note]
    if noted:
        lines += ["", "Columns read differently:"]
        lines += [f"- {i.name}: {i.note} ({i.role})" for i in noted]
    if fitted.failures:
        lines += ["", "Models left out:"]
        lines += [f"- {name}: {why}" for name, why in fitted.failures.items()]
    return lines


def explain(fitted, words: _wording.Words) -> str:
    """Describes the data, the result and what to look out for."""
    count, events = fitted.total
    lines = [
        f"Predicts when {words.event!r} happens. It happened in {events:,} of "
        f"{count:,} rows and not yet in {count - events:,}.",
        *_result(fitted),
        *_trust(fitted, words),
        *_limits(fitted, words),
        *_doubts(fitted),
        *_reasons(fitted, words),
        *_notes(fitted),
    ]
    return "\n".join(lines)
