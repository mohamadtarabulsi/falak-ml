# SPDX-License-Identifier: SUL-1.0
"""Guesses from names and values what each column of a table is for."""

from collections import abc

import pandas as pd

from falak_ml.forecast import _column_roles

_WORDS = {
    "answer": (
        "target label churn churned left cancelled canceled default defaulted "
        "repaid approved survived fraud sold returned price outcome class y"
    ),
    "treated": (
        "treated treatment discount campaign coupon promo promotion offer "
        "variant exposed emailed mailed voucher program"
    ),
    "result": (
        "sales revenue spend spent amount orders visits profit conversion "
        "converted bought purchases score outcome result"
    ),
    "time": (
        "duration tenure lifetime months weeks days hours years age time "
        "survival"
    ),
    "event": (
        "event left churn churned cancelled canceled failed failure died death "
        "happened broke broken stopped"
    ),
    "channel": (
        "tv radio search social display facebook google instagram tiktok "
        "youtube email print billboard billboards ads newspaper podcast "
        "affiliate linkedin"
    ),
    "actual": "actual actuals outcome observed real sales sold demand",
}
_PAIRED = ("treated", "event")


def _numeric(values: pd.Series) -> bool:
    """Says whether a column holds amounts instead of two answers."""
    return pd.api.types.is_numeric_dtype(values) and values.nunique() > 2


def named(frame: pd.DataFrame, role: str) -> list[str]:
    """Lists the columns whose name and values fit a role, best word first.

    Args:
        frame: Table with one row per date, customer or order.
        role: answer, treated, result, time, event, channel or actual.

    Returns:
        Names of columns, possibly none.
    """
    order = {word: rank for rank, word in enumerate(_WORDS[role].split())}
    found = {}
    for name in frame:
        ranks = [order[w] for w in _column_roles.words(str(name)) if w in order]
        # What was done and what happened are yes or no. The rest are amounts.
        two = frame[name].dropna().astype(str).str.strip()
        fits = two[two.ne("")].nunique() == 2
        if role == "answer":
            fits = not pd.api.types.is_datetime64_any_dtype(frame[name])
        elif role not in _PAIRED:
            fits = _numeric(frame[name])
        if ranks and fits:
            found[name] = min(ranks)
    return sorted(found, key=found.__getitem__)


def first(frame: pd.DataFrame, role: str, but: abc.Container = ()) -> str:
    """Returns the best column for a role, or an empty text."""
    return next((n for n in named(frame, role) if n not in but), "")


def answer(frame: pd.DataFrame) -> str:
    """Guesses which column people want to predict.

    Tables for machine learning usually end with it, so the last column counts
    if no name fits, unless every row has its own value there.
    """
    last = frame.columns[-1]
    if known := first(frame, "answer"):
        return known
    text = not pd.api.types.is_numeric_dtype(frame[last])
    return "" if text and frame[last].nunique() > len(frame) / 2 else last


def models(frame: pd.DataFrame) -> tuple[str, str] | None:
    """Finds the forecasts of two models beside the outcome.

    Returns:
        The model in use and the new one, or None. A column called new is the
        new one, or else the later column.
    """
    if not (actual := first(frame, "actual")):
        return None
    numbers = [n for n in frame if n != actual and _numeric(frame[n])]
    if len(numbers) != 2:
        return None
    numbers.sort(key=lambda name: "new" in _column_roles.words(str(name)))
    actuals = frame[actual]
    # Forecasts move with the outcome. Prices and visitors have other sizes.
    near = [
        (frame[name] - actuals).abs().median() < 0.5 * actuals.abs().median()
        for name in numbers
    ]
    return (numbers[0], numbers[1]) if all(near) else None
