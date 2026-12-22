# SPDX-License-Identifier: SUL-1.0
"""Checks for models that turn history into forecasts."""

from collections import abc
import types

import numpy as np
import pandas as pd

from falak_ml.checks import _change_checks
from falak_ml.checks import _forecast_case
from falak_ml.checks import _registry
from falak_ml.checks import _score_checks
from falak_ml.forecast import _input_leaks
from falak_ml.forecast._past_words import listed, plural

_KEYS = ["unique_id", "ds"]
_NOISE = 1e-6
_UNITS = 1000.0
# Shares of the usual error that a change may move forecasts by.
_SAME = 1e-3
_VISIBLE = 0.01
_ROUGH = 0.25


def _worst(findings: list[_registry.Finding]) -> _registry.Finding:
    """Joins several results into one with the most serious status."""
    ranks = (_registry.FAIL, _registry.UNKNOWN, _registry.PASS)
    first = min(findings, key=lambda item: ranks.index(item.status))
    text = " ".join(item.text for item in findings)
    return _registry.Finding(first.status, text, first.next_step)


def _line(case: _forecast_case.ForecastCase, title: str):
    """Takes one line from the report on past forecasts."""
    table = case.result.checks
    found = table[table["check"] == title]
    if found.empty:
        return None
    row = found.iloc[0]
    return _registry.Finding(row["status"], row["finding"], row["next_step"])


def answers(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Counts blank forecasts."""
    blank = int((~np.isfinite(case.rows["prediction"])).sum())
    count = plural(len(case.rows), "forecast")
    dates = plural(len(case.calls), "past date")
    note = "".join(f" {note}." for note in case.notes)
    if blank:
        return _registry.failed(
            f"{blank:,} of {count} from {dates} are blank.{note}",
            "Look at those items first. The other checks leave them out.",
        )
    return _registry.passed(f"{count} from {dates}, none blank.{note}")


def baseline(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Compares errors with the last value and with last week or year."""
    found = []
    for title in case.result.checks["check"]:
        words = title.removeprefix("Beats repeating ")
        if words != title:
            line = _line(case, title)
            text = f"Against {words}: {line.text}"
            found.append(_registry.Finding(line.status, text, line.next_step))
    return _worst(found)


def leaks(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Looks for planned inputs and forecasts that know the outcome."""
    found = _line(case, "Made without knowing the outcome")
    inputs = _input_leaks.scan(
        types.SimpleNamespace(
            known=case.plan.known,
            past=(),
            freq=case.plan.freq,
            horizon=case.plan.horizon,
        ),
        case.panel.frame,
    )["input"].tolist()
    if inputs:
        return _registry.failed(
            f"{listed(map(repr, inputs))} can be used to work out values from "
            "the future.",
            "Leave these inputs out, or set known_at to when they were known.",
        )
    if found.status == _registry.FAIL:
        return _registry.failed(
            found.text,
            "Look for a model that was trained on these dates, and pass the "
            "table it was trained on as training to test on later ones.",
        )
    return _registry.passed("Nothing suggests knowledge of later values.")


def bias(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Tests whether forecasts lean one way."""
    return _line(case, "Neither too high nor too low on average")


def ranges(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Counts how often the ranges held the outcome."""
    found = _line(case, "Ranges hold as often as they claim")
    if found is None:
        return _registry.unknown(
            "The model gives no ranges.",
            "Return the columns lower and upper to test them.",
        )
    return found


def groups(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Looks for items on which repeating the last value is better."""
    rows = case.rows[np.isfinite(case.rows["prediction"])]
    model = (rows["prediction"] - rows["actual"]).abs().to_numpy()
    guess = (rows["reference"] - rows["actual"]).abs().to_numpy()
    if rows["unique_id"].nunique() < 2:
        return _registry.passed("There is only one item.")
    return _score_checks.compare(
        "average error",
        model,
        guess,
        {"item": rows["unique_id"].reset_index(drop=True)},
        [pd.factorize(rows["origin"])[0]],
        fewest=min(_score_checks.FEWEST, len(case.calls) * case.plan.horizon),
    )


def latest(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Compares the later half of the dates with the earlier half."""
    return _line(case, "Not getting worse over time")


def steady(check: abc.Callable) -> abc.Callable:
    """Skips a check that means nothing if answers change by themselves."""

    def run(case: _forecast_case.ForecastCase) -> _registry.Finding:
        """Runs the check on a model that repeats its answers."""
        if case.jitter > _SAME:
            return _registry.unknown(
                "The answers change from one call to the next.",
                "Set a random seed, then run this check again.",
            )
        return check(case)

    return run


def _moved(gap: float) -> str:
    """Words a change of the forecasts."""
    if np.isinf(gap):
        return "Some forecasts turn blank"
    if gap > 2:
        return f"The forecasts move by {gap:,.0f} times the usual error"
    return f"The forecasts move by {gap:.1%} of the usual error"


def repeat(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Asks the same question twice and looks for changes to the data."""
    call = case.calls[-1]
    history, later = call.history.copy(), call.future.copy()
    case.forecaster.ask(history, later, freq=case.plan.freq)
    if not (history.equals(call.history) and later.equals(call.future)):
        return _registry.failed(
            "The model changes the table that it is given.",
            "Let it work on a copy, or your data changes with each call.",
        )
    if case.jitter <= _SAME:
        return _registry.passed("Asked twice, it gives the same forecasts.")
    return _registry.failed(
        f"{_moved(case.jitter)} from one call to the next.",
        "Set a random seed, or switch off sampling and dropout.",
    )


def future(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Asks the earliest question again after the model has seen the rest."""
    call = case.calls[0]
    gap = case.gap(call.answer, case.ask(call.history, call.future))
    if gap <= _SAME:
        return _registry.passed(
            "It gives the earliest forecast again after seeing later values."
        )
    return _registry.failed(
        f"{_moved(gap)} once the model has seen later values.",
        "Look for something it stores between calls, such as a list or a "
        "scale, and start afresh for each forecast.",
    )


def order(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Puts the items in the opposite order."""
    call = case.calls[-1]
    items = call.history["unique_id"].unique()
    if len(items) < 2:
        return _registry.passed("There is only one item.")
    turned = [
        frame.sort_values(
            "unique_id",
            key=lambda column: -pd.factorize(column)[0],
            kind="stable",
            ignore_index=True,
        )
        for frame in (call.history, call.future)
    ]
    gap = case.gap(call.answer, case.ask(*turned))
    if gap <= _SAME:
        return _registry.passed(
            "Items in another order get the same forecasts."
        )
    return _registry.failed(
        f"{_moved(gap)} when the items come in another order.",
        "Match answers by unique_id and ds, not by position.",
    )


def noise(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Changes past values by a millionth of their spread."""
    call = case.calls[-1]
    values = call.history["y"]
    step = np.random.default_rng(0).standard_normal(len(values))
    shaken = call.history.assign(y=values + _NOISE * values.std() * step)
    gap = case.gap(call.answer, case.ask(shaken, call.future))
    if gap <= _VISIBLE:
        return _registry.passed(
            "A millionth more or less in past values changes nothing visible."
        )
    return _registry.failed(
        f"{_moved(gap)} when past values change by a millionth.",
        "Look for exact matches with stored values, or very large weights.",
    )


def units(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Gives the history in thousandths and expects the same picture."""
    call = case.calls[-1]
    scaled = call.history.assign(y=call.history["y"] * _UNITS)
    after = case.ask(scaled, call.future)
    after["prediction"] /= _UNITS
    gap = case.gap(call.answer, after)
    if gap <= _ROUGH:
        return _registry.passed(
            "Kilograms or grams, the forecasts say the same."
        )
    finding = (
        f"{_moved(gap)} when the history comes in another unit, such as grams "
        "for kilograms."
    )
    if case.forecaster.since is not None:
        return _registry.unknown(
            f"{finding} That is normal for a fitted model.",
            "Always pass the unit of its training data.",
        )
    return _registry.failed(
        finding,
        "Always pass the unit that the model was made for, or divide each "
        "item by its usual size before the model and multiply after.",
    )


def missing(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Empties one past value of each item."""
    call = case.calls[-1]
    history = call.history.reset_index(drop=True)
    sizes = history.groupby("unique_id")["y"].transform("size")
    place = history.groupby("unique_id").cumcount()
    gapped = history.assign(y=history["y"].mask(place == sizes // 2))
    try:
        after = case.ask(gapped, call.future)
    except Exception as error:  # pylint: disable=broad-exception-caught
        # Every library stops in its own way.
        reason = _change_checks.reason(error)
        return _registry.failed(
            f"It stops with an error at one missing past value: {reason}",
            "Fill gaps before the model, for example with "
            "forecast.prepare_history.",
        )
    room = np.ptp(history["y"]) or 1.0
    inside = after["prediction"].between(
        history["y"].min() - room, history["y"].max() + room
    )
    if inside.all():
        return _registry.passed("One missing past value per item does no harm.")
    return _registry.failed(
        f"One missing past value per item makes {(~inside).mean():.0%} of the "
        "forecasts blank or absurd.",
        "Fill gaps before the model, for example with "
        "forecast.prepare_history.",
    )


def speed(case: _forecast_case.ForecastCase) -> _registry.Finding:
    """Reports how long one forecast date takes."""
    each = [call.seconds / len(call.future) for call in case.calls]
    usual, limit = float(np.median(each)), case.plan.slowest
    rows = plural(len(case.calls[0].future), "forecast")
    whole = float(np.median([call.seconds for call in case.calls]))
    finding = f"{rows} take {_change_checks.length(whole)}"
    if usual > limit:
        return _registry.failed(
            f"{finding}, more than {_change_checks.length(limit)} each.",
            "Use a smaller model, or raise slowest.",
        )
    return _registry.passed(f"{finding}.")
