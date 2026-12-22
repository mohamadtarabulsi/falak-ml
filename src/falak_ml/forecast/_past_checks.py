# SPDX-License-Identifier: SUL-1.0
"""Judges the past forecasts of one forecaster."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _past_doubts
from falak_ml.forecast import _past_rows
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast import no_change
from falak_ml.forecast._past_words import amount, plural
from falak_ml.forecast._trust_checks import FAIL, Line, PASS, UNKNOWN

_CONFIDENCE = 0.95
# Smaller shares of the actual total are not worth acting on.
_SMALL = 0.05
_SMALL_BIAS = 0.02
# A share that is written as 0.0%.
_NOTHING = 0.0005
_WORSE = 0.1
_FEWEST = 8


def steady(rows: pd.DataFrame, gap: pd.Series) -> dict:
    """Tests whether the average of a value differs from zero.

    Values are averaged per forecast date first, because errors of one date
    tend to go the same way.

    Args:
        rows: Forecasts with origin and ds.
        gap: Value of each forecast.

    Returns:
        The mean over the dates as gap, its p_value, the number of origins
        and a status of below, above, unclear, identical or too_few.
    """
    table = rows[["origin", "ds"]].assign(loss=gap, reference_loss=0.0, gap=gap)
    found = no_change.summarize(table, _CONFIDENCE)
    if found["p_value"] < 1 - _CONFIDENCE:
        found["status"] = "below" if found["gap"] < 0 else "above"
    return found


def against(rows: pd.DataFrame, guess: pd.Series) -> pd.Series | None:
    """Compares errors with those of another forecast of the same targets.

    Args:
        rows: Forecasts of one forecaster.
        guess: The other forecast, missing where there was none.

    Returns:
        The row of a no-change report, or None without anything to compare.
    """
    frame = pd.DataFrame(
        {
            "model": "model",
            "unique_id": rows["item"],
            "ds": rows["ds"],
            "origin": rows["origin"],
            "horizon": rows["ahead"],
            "available_at": rows["ds"],
            "prediction": rows["forecast"] * rows["weight"],
            "actual": rows["actual"] * rows["weight"],
            "reference": guess * rows["weight"],
        }
    ).dropna(subset="reference")
    if frame.empty:
        return None
    return no_change.compare_no_change(frame).table.iloc[0]


def beats(found: pd.Series | None, words: str) -> Line:
    """Words the comparison with a simple guess known at the time."""
    check = f"Beats repeating {words}"
    if found is None:
        return Line(
            check,
            UNKNOWN,
            "No actual value from long enough before the forecasts is known.",
            "Add earlier actual values.",
        )
    dates = plural(found.origins, "forecast date")
    if found.status == "identical":
        return Line(
            check,
            FAIL,
            f"The forecasts are that guess on all {dates}.",
            "Save the effort, or change how the forecasts are made.",
        )
    if not np.isfinite(found.skill):
        # A share of no error at all says nothing.
        return Line(
            check,
            FAIL,
            f"That guess was exactly right on all {dates}.",
            "Use the simple guess until it starts to miss.",
        )
    side = "smaller" if found.skill > 0 else "larger"
    finding = f"The errors are {abs(found.skill):.0%} {side} over {dates}"
    if found.status == "better":
        return Line(check, PASS, f"{finding}.")
    unclear = found.status == "unclear"
    if found.status == "too_few" or (unclear and found.skill > _SMALL):
        return Line(
            check,
            UNKNOWN,
            f"{finding}, too few to rule out luck.",
            "Check again with more forecast dates.",
        )
    luck = ", which could be luck" if unclear else ""
    return Line(
        check,
        FAIL,
        f"{finding}{luck}.",
        "Use the simple guess until the forecasts beat it.",
    )


def bias_share(rows: pd.DataFrame) -> float:
    """Returns the total error as a share of the actual total."""
    total = (rows["actual"].abs() * rows["weight"]).sum()
    summed = (rows["error"] * rows["weight"]).sum()
    return summed / total if total > 0 else np.nan


def _told(rows: pd.DataFrame, lean: float, share: float, unit: str) -> str:
    """Says by how much the forecasts are too high or too low."""
    if rows["error"].eq(0).all():
        return "No forecast is off"
    if abs(share) < _NOTHING:
        return "Errors up and errors down cancel out"
    side = "high" if lean > 0 else "low"
    finding = f"They are too {side} by {amount(abs(lean))}{unit} on average"
    if np.isfinite(share):
        finding += f", {abs(share):.1%} of the actual total"
    return finding


def balance(rows: pd.DataFrame, unit: str) -> Line:
    """Checks whether forecasts are too high or too low on average.

    Args:
        rows: Forecasts of one forecaster.
        unit: Words for errors in money, or nothing. Many cheap units can be
            too high while the few expensive ones are too low.
    """
    check = "Neither too high nor too low on average"
    share = bias_share(rows)
    lean = (rows["error"] * rows["weight"]).mean()
    finding = _told(rows, lean, share, unit)
    status = steady(rows, rows["error"] * rows["weight"])["status"]
    small = np.isfinite(share) and abs(share) < _SMALL_BIAS
    if status in ("above", "below") and not small:
        change = "Lower" if lean > 0 else "Raise"
        return Line(
            check,
            FAIL,
            f"{finding}, too steady to be luck.",
            f"{change} the forecasts, or find out why they lean one way.",
        )
    if small or status == "identical" or not abs(share) > _SMALL:
        return Line(check, PASS, f"{finding}.")
    return Line(
        check,
        UNKNOWN,
        f"{finding}, which could still be luck.",
        "Check again with more forecast dates.",
    )


def ranges(rows: pd.DataFrame, level: float | None) -> Line | None:
    """Counts how often the ranges held the outcome."""
    if not {"lower", "upper"}.issubset(rows):
        return None
    rows = rows.dropna(subset=["lower", "upper"])
    if rows.empty:
        return None
    check = "Ranges hold as often as they claim"
    crossed = int((rows["lower"] > rows["upper"]).sum())
    if crossed:
        count = plural(crossed, "range")
        return Line(
            check,
            FAIL,
            f"{count} end below their start.",
            "Check that lower and upper aren't swapped.",
        )
    held = rows["actual"].between(rows["lower"], rows["upper"])
    finding = f"They held {held.mean():.0%} of the outcomes"
    if level is None:
        return Line(
            check,
            UNKNOWN,
            f"{finding}. The file doesn't say how many they should hold.",
            "Pass level=0.8 for ranges that claim 80%.",
        )
    finding += f" and claim {level:.0%}"
    missing = level - held.mean()
    status = steady(rows, held - level)["status"]
    if status == "below" and missing > _SMALL:
        return Line(
            check,
            FAIL,
            f"{finding}. They are too narrow.",
            "Widen the ranges before planning stock or cash with them.",
        )
    if missing > _SMALL:
        return Line(
            check,
            UNKNOWN,
            f"{finding}, which could still be bad luck.",
            "Check again with more forecast dates.",
        )
    if status == "above" and -missing > _SMALL:
        finding += ", so they are wider than they need to be"
    return Line(check, PASS, f"{finding}.")


def _by_date(rows: pd.DataFrame, size: pd.Series) -> pd.Series:
    """Divides the error of each date by what is usual at its distances.

    Later dates often have outcomes for short distances only, which would
    look like progress if errors weren't compared with the same distance.
    """
    leads = rows["ahead"]
    usual = rows["loss"].groupby(leads).sum() / size.groupby(leads).sum()
    expected = (size * leads.map(usual)).groupby(rows["origin"]).sum()
    summed = rows["loss"].groupby(rows["origin"]).sum()
    return (summed / expected.where(expected > 0)).dropna().sort_index()


def _change(rows: pd.DataFrame, size: pd.Series) -> float:
    """Returns the growth of the error from the first to the last dates.

    Returns:
        The later half over the earlier half, less one. Zero if the change
        could be luck.
    """
    dates = _by_date(rows, size)
    half = len(dates) // 2
    if not half:
        return 0.0  # Every error is zero.
    both = pd.concat([dates.iloc[:half], dates.iloc[-half:]])
    sign = np.repeat([-1.0, 1.0], half)
    ends = rows.groupby("origin")["ds"].max()[both.index]
    table = pd.DataFrame({"origin": both.index, "ds": ends.to_numpy()})
    gap = pd.Series((both.to_numpy() - both.mean()) * sign)
    if steady(table, gap)["status"] not in ("above", "below"):
        return 0.0
    early, late = both.iloc[:half].mean(), both.iloc[half:].mean()
    return late / early - 1 if early > 0 else np.inf


def trend(rows: pd.DataFrame) -> Line:
    """Compares the errors of the later half of dates with the earlier half."""
    check = "Not getting worse over time"
    count = rows["origin"].nunique()
    if count < _FEWEST:
        dates = plural(count, "forecast date")
        verb = "is" if count == 1 else "are"
        return Line(
            check,
            UNKNOWN,
            f"{dates} {verb} too few to compare.",
            f"Check again with {_FEWEST} or more forecast dates.",
        )
    # Errors can grow because sales do, and shares can grow because sales
    # shrink. Only a change in both says something about the forecasts.
    size = rows["actual"].abs() * rows["weight"]
    changes = [_change(rows, item) for item in (rows["weight"], size)]
    smallest = min(changes, key=abs)
    if min(changes) <= 0 <= max(changes):
        return Line(check, PASS, "Errors show no clear change over time.")
    side = "larger" if smallest > 0 else "smaller"
    finding = (
        f"Errors in the later half of the dates are {abs(smallest):.0%} "
        f"{side} than in the earlier half"
    )
    if smallest > _WORSE:
        return Line(
            check,
            FAIL,
            f"{finding}.",
            "Look for what changed, and refresh the model or the method.",
        )
    return Line(check, PASS, f"{finding}.")


def honest(past: _past_rows.Past, rows: pd.DataFrame, late: int) -> Line:
    """Looks for forecasts that were written with later knowledge."""
    check = "Made without knowing the outcome"
    found = _past_doubts.find(past, rows)
    if late:
        count = plural(late, "forecast")
        found.insert(
            0,
            f"{count} carry a date after their period was "
            "over and were left out",
        )
    if not found:
        return Line(check, PASS, "Nothing suggests later knowledge.")
    text = ". ".join(item[0].upper() + item[1:] for item in found)
    return Line(
        check,
        FAIL,
        f"{text}.",
        "Ask when and how these forecasts were stored before trusting them.",
    )


def judge(
    past: _past_rows.Past, rows: pd.DataFrame, late: int, guesses: dict
) -> list[Line]:
    """Runs every check on the forecasts of one model.

    Args:
        past: All forecasts with the calendar and outcomes.
        rows: Forecasts of the model.
        late: Number of its forecasts that were made after the fact.
        guesses: Comparisons with the guesses named last and season.

    Returns:
        One line per check that applies.
    """
    lines = [
        honest(past, rows, late),
        beats(guesses["last"], "the last known value"),
    ]
    season, dates = past.calendar.season, past.calendar.dates
    if season > 1:
        step = pd.Timedelta(np.median(np.diff(dates)))
        lines.append(beats(guesses["season"], plain.season_ago(season, step)))
    unit = " in money" if past.priced else ""
    lines += [balance(rows, unit), ranges(rows, past.level), trend(rows)]
    return [line for line in lines if line is not None]
