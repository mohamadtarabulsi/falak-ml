# SPDX-License-Identifier: SUL-1.0
"""Scores the dates of a model trial and says what to do."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _always_valid
from falak_ml.forecast import _log_tables as tables
from falak_ml.forecast import _preferred
from falak_ml.forecast import _trial_entries as entries
from falak_ml.forecast import loss_tests

# Longest wait worth planning for, in days.
_PATIENCE = 730
_UNITS = (
    (2, 1 / 24, "hour"),
    (14, 1, "day"),
    (60, 7, "week"),
    (np.inf, 30.4, "month"),
)
_COLUMNS = ["origin", "live", "candidate", "gain", "switch", "keep"]


@dataclasses.dataclass(frozen=True, eq=False)
class TrialReport:
    """The state of a trial after the outcomes recorded so far.

    Attributes:
        decision: "switch", "keep" or "wait". An answer never changes back.
        verdict: The result in words.
        gain: Share of the live model's error that the new one removes, or
            NaN before the first outcome.
        dates: Forecast dates that count so far.
        more_dates: Estimated dates still needed at the same gain, 0 once
            there is an answer, or None if two years aren't enough.
        table: One row per counted date with both errors, the gain so far and
            the evidence for each answer, where 1 is enough.
        notes: Dates that are waiting, late or without a new forecast.
    """

    decision: str
    verdict: str
    gain: float
    dates: int
    more_dates: int | None
    table: pd.DataFrame
    notes: tuple[str, ...]

    def __str__(self):
        return "\n".join([self.verdict, *self.notes])


def _count(number: int, unit: str) -> str:
    """Writes a number with its unit in singular or plural."""
    return f"{number} {unit}" + ("s" if number != 1 else "")


def wait(days: float) -> str:
    """Describes a wait in the unit a person would use."""
    for limit, size, unit in _UNITS:
        if days < limit:
            break
    return _count(max(1, round(days / size)), f"more {unit}")


def _spacing(origins: pd.DatetimeIndex) -> float | None:
    """Returns the usual days between forecasts."""
    if len(origins) < 2:
        return None
    return (
        (origins[-1] - origins[0]) / pd.Timedelta(1, "D") / (len(origins) - 1)
    )


def _losses(rows: pd.DataFrame, score: abc.Callable) -> pd.DataFrame:
    """Scores both models on every date whose outcomes are all known.

    Dates come in the order they were completed, so that a late outcome
    can't change an earlier answer.
    """
    if rows.empty:
        return pd.DataFrame(columns=["origin", *entries.SIDES])
    order = rows.groupby("origin")["arrived"].max().sort_values(kind="stable")
    rows = rows[rows["actual"].notna()]
    both = pd.concat(
        rows.assign(model=side, prediction=rows[side]) for side in entries.SIDES
    )
    losses = _preferred.date_losses(both, score)
    losses = losses.reindex(order.index).dropna()
    return losses[entries.SIDES].reset_index(names="origin")


def _notes(ledger, rows: pd.DataFrame, waiting: pd.DataFrame) -> list[str]:
    """Lists what a reader should know about the dates behind the result."""
    notes = []
    if ledger.rules["replay"]:
        notes.append("This is a replay of past dates, not a live trial.")
    late = ledger.forecasts["late"].eq(True) & (not ledger.rules["replay"])
    for chosen, text in (
        (
            ledger.forecasts[late],
            "{} logged after the first period had ended. Those don't count.",
        ),
        (
            rows[rows["failed"].notna()],
            "{} without a new forecast. The live forecast stands in there, "
            "which counts as no gain.",
        ),
        (waiting, "{} waiting for outcomes, starting with "),
    ):
        if len(chosen):
            dates = _count(chosen["origin"].nunique(), "forecast date")
            notes.append(text.format(dates))
    if len(waiting):
        notes[-1] += tables.first(waiting) + "."
    return notes


def _words(gain: float, whose: str = "The new model's") -> str:
    """Describes the size of the difference."""
    if not np.isfinite(gain):
        return "The live model made no error"
    if abs(gain) < 0.0005:
        return f"{whose} error is about the same"
    side = "lower" if gain > 0 else "higher"
    return f"{whose} error is {abs(gain):.1%} {side}"


def _verdict(evidence, gain: float, dates: int, rules, spacing) -> str:
    """Says what to do and why."""
    counted = _count(dates, "date")
    if evidence.answer:
        side, count = evidence.answer
        least = 100 * rules["min_gain"]
        asked = f"the {least:.3g}% you asked for" if least else "zero"
        clear = f"over {counted}. After {count} dates it was clear that the"
        if side == "switch":
            its = _words(gain, "Its")
            return (
                f"Switch to the new model. {its} {clear} "
                f"gain is more than {asked}."
            )
        return (
            f"Keep the live model. {_words(gain)} {clear} gain is less than "
            f"{asked}."
        )
    seen = f"{_words(gain)} over {counted}"
    if evidence.more is None:
        return (
            f"Too close to call. {seen}. At this rate two more years wouldn't "
            "settle it. Keep the live model unless the new one is easier to "
            "run."
        )
    need = _count(evidence.more, "more date")
    if spacing:
        need = wait(evidence.more * spacing)
    if dates < evidence.first:
        return (
            f"Not enough yet, at least {need}. Outcomes are in for {dates} "
            f"of the {evidence.first} dates needed for a first look."
        )
    return f"Not enough yet, about {need} at this rate. {seen}."


def build(ledger: entries.Ledger, score: abc.Callable) -> TrialReport:
    """Reads the log and runs the test after every date.

    Args:
        ledger: The recorded forecasts and outcomes.
        score: Returns the loss of each model from the rows of one date.
    """
    rules, rows = ledger.rules, ledger.results()
    if not rules["replay"]:
        rows = rows[rows["late"].ne(True)]
    pending = rows["arrived"].isna().groupby(rows["origin"]).transform("any")
    losses = _losses(rows[~pending], score)
    ends = rows.groupby("origin")["ds"].max()
    spacing = _spacing(ends.index)
    live, new = (losses[side].to_numpy(dtype=float) for side in entries.SIDES)
    evidence = _always_valid.follow(
        (1 - rules["min_gain"]) * live - new,
        losses["origin"].to_numpy(),
        ends.reindex(losses["origin"]).to_numpy(),
        shared=loss_tests.overlap(ends.index, ends) if len(ends) else 0,
        confidence=rules["confidence"],
        limit=int(_PATIENCE / spacing) if spacing else _PATIENCE,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        gains = 1 - new.cumsum() / live.cumsum()
    table = losses.assign(
        gain=gains, switch=evidence.switch, keep=evidence.keep
    )
    gain = float(gains[-1]) if len(gains) else np.nan
    return TrialReport(
        evidence.answer[0] if evidence.answer else "wait",
        _verdict(evidence, gain, len(losses), rules, spacing),
        gain,
        len(losses),
        evidence.more,
        table[_COLUMNS],
        tuple(_notes(ledger, rows, rows[rows["arrived"].isna()])),
    )
