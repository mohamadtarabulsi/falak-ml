# SPDX-License-Identifier: SUL-1.0
"""Explain forecasts of new products in plain sentences."""

import numpy as np

from falak_ml.forecast import _launch_data as launch_data
from falak_ml.forecast import _launch_models as launch_models

# Tested launches that are needed to judge a range.
_ENOUGH = 20


def _several(count: int, one: str, more: str) -> str:
    """Returns a number with the word that follows it."""
    return f"{count:,} {one if count == 1 else more}"


def _comparison(planner) -> list[str]:
    """Says which model is used and what it is worth."""
    board = planner.tested.board().set_index("model")["error"]
    count, model = len(planner.tested.rows), planner.model
    lines = [
        f"The models were compared on the {count:,} latest launches, each "
        "forecast from what was known before it.",
        f"{model} did best: its total was off by {board[model]:.0%} of "
        "what was sold.",
    ]
    if model in launch_models.SIMPLE:
        if len(board) > len(launch_models.SIMPLE):
            lines.append(
                "No model that uses all details beat this simple average, so "
                "the details say little about sales."
            )
        return lines
    simple = board[[*launch_models.SIMPLE]].min()
    lines.append(
        f"The best simple average was off by {simple:.0%}, so the details "
        f"take away {1 - board[model] / simple:.0%} of its error."
    )
    return lines


def _ranges(planner, level: float) -> list[str]:
    """Says how often past launches ended inside their range."""
    inside, checked = planner.tested.covered(planner.model, level)
    if checked < _ENOUGH:
        several = _several(checked, "launch", "launches")
        return [
            f"Only {several} could check the ranges, so don't rely on them."
        ]
    return [
        f"Ranges are meant to hold {level:.0%} of all launches. They held "
        f"{inside / checked:.0%} of {checked:,} launches at the start of sales."
    ]


def notes(planner, rows: np.ndarray) -> tuple[str, ...]:
    """Lists what was assumed.

    Args:
        planner: Chosen model with all data.
        rows: Positions of the products that are forecast.
    """
    shop, found = planner.shop, []
    if not planner.columns:
        found.append(
            "Nothing is known about the products, so every launch gets the "
            "same forecast."
        )
    for column in planner.columns:
        if column.note:
            found.append(f"{column.name} {column.note} ({column.role}).")
    if shop.months(shop.now) is None:
        found.append(
            "There is less than a year of sales, so the month of a launch "
            "doesn't count."
        )
    known = np.flatnonzero(shop.start == launch_data.UNKNOWN)
    if len(known):
        several = _several(len(known), "product was", "products were")
        found.append(
            f"{several} sold from the start of the data and can't show how a "
            "launch begins."
        )
    if (shop.start[rows] < shop.now).any():
        found.append(
            "Products that are already on sale get a mix of this forecast and "
            "their own sales. The weight comes from past launches."
        )
    return tuple(found)


def explain(planner, table, sentences, level: float) -> str:
    """Describes the forecasts and how far to trust them."""
    first = table.iloc[0]
    products = _several(len(table), "product", "products")
    periods = _several(planner.horizon, "period", "periods")
    lines = [
        f"Forecast {products} over {periods}. {first.unique_id} is expected "
        f"to sell {first.expected:,.0f}, and between {first.lower:,.0f} and "
        f"{first.upper:,.0f} in {level:.0%} of cases.",
        "",
        *_comparison(planner),
        *_ranges(planner, level),
    ]
    if sentences:
        lines += ["", "Notes:", *(f"- {note}" for note in sentences)]
    return "\n".join(lines)
