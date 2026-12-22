# SPDX-License-Identifier: SUL-1.0
"""Totals past forecasts by item and month and explains the result."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _past_checks as checks
from falak_ml.forecast import _past_rows
from falak_ml.forecast import trust
from falak_ml.forecast._past_words import amount, listed, plural

_HALF = 0.5
_MOST_NAMED = 5
_FEWEST_AHEAD = 8
# A month is worth naming from this many times its even share of the error.
_STANDS_OUT = 2


def totals(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Adds up errors in groups, with their share of each model's total.

    Args:
        rows: Scored forecasts.
        by: Columns to group by, starting with model.

    Returns:
        One row per group. error is the total miss in units, or in money if
        prices are known. bias is the mean of forecast minus actual.
    """
    sizes = rows.assign(
        miss=rows["error"].abs(),
        size=rows["actual"].abs() * rows["weight"],
        lean=rows["error"] * rows["weight"],
    )
    table = sizes.groupby(by, sort=False, as_index=False, observed=True).agg(
        forecasts=("miss", "size"),
        mae=("miss", "mean"),
        bias=("error", "mean"),
        error=("loss", "sum"),
        size=("size", "sum"),
        lean=("lean", "sum"),
    )
    size = table.pop("size").replace(0, np.nan)
    table["wape"] = table["error"] / size
    table["bias_share"] = table.pop("lean") / size
    whole = table.groupby("model")["error"].transform("sum")
    table["share_of_error"] = table["error"] / whole.replace(0, np.nan)
    return table


def by_item(rows: pd.DataFrame) -> pd.DataFrame:
    """Lists the items with the most error first."""
    table = totals(rows, ["model", "item"])
    return table.sort_values(
        ["model", "error"], ascending=[True, False], ignore_index=True
    )


def by_month(rows: pd.DataFrame) -> pd.DataFrame:
    """Lists the months in order."""
    months = rows["ds"].dt.strftime("%Y-%m")
    table = totals(rows.assign(month=months), ["model", "month"])
    return table.sort_values(["model", "month"], ignore_index=True)


def by_ahead(rows: pd.DataFrame) -> pd.DataFrame:
    """Lists the distances between a forecast and its target."""
    table = totals(rows, ["model", "ahead"])
    return table.sort_values(["model", "ahead"], ignore_index=True)


def _opening(past: _past_rows.Past, rows: pd.DataFrame) -> str:
    """Says what was compared."""
    first, last = rows["ds"].min(), rows["ds"].max()
    count = plural(len(rows), "forecast")
    items = plural(rows["item"].nunique(), "item")
    span = f"from {first:%Y-%m-%d} to {last:%Y-%m-%d}"
    if first == last:
        span = f"on {first:%Y-%m-%d}"
    text = f"Compared {count} of {items} with what happened {span}"
    if not past.dated:
        return f"{text}."
    near, far = rows["ahead"].min(), rows["ahead"].max()
    unit = past.calendar.unit
    span = plural(far, unit)
    if near < far:
        span = f"{near} to {span}"
    return (
        f"{text}. Targets lie {span} "
        f"after the last {unit} that was over when the forecast was made."
    )


def _size(past: _past_rows.Past, row) -> str:
    """Says how far off the forecasts are."""
    text = f"An average forecast is off by {amount(row.mae)}."
    if np.isfinite(row.wape):
        text += f" All errors add up to {row.wape:.1%} of the actual total"
        if past.priced:
            text += f" in money, or {amount(row.error)}"
        text += "."
    return text


def _items(table: pd.DataFrame) -> str | None:
    """Names the few items that make up half of the error."""
    ordered = table.sort_values("error", ascending=False, kind="stable")
    shares = ordered["share_of_error"]
    if len(ordered) < 3 or not shares.iloc[0] > 0:
        return None
    count = int((shares.cumsum() < _HALF).sum()) + 1
    named = [
        f"{row.item} ({row.share_of_error:.0%})"
        for row in ordered.head(min(count, _MOST_NAMED)).itertuples()
    ]
    if count > _MOST_NAMED:
        return f"The items with the most error are {listed(named)}."
    return (
        f"Half of the error comes from {count} of {len(ordered)} items: "
        f"{listed(named)}."
    )


def _months(table: pd.DataFrame) -> str | None:
    """Names the month with the most error if it stands out."""
    shares = table["share_of_error"]
    if len(table) < 3 or not shares.max() >= _STANDS_OUT / len(table):
        return None
    top = table.loc[shares.idxmax()]
    month, share = top["month"], top["share_of_error"]
    return f"The worst month is {month}, with {share:.0%} of the error."


def _distance(past: _past_rows.Past, table: pd.DataFrame) -> str | None:
    """Compares the nearest forecasts with the farthest ones."""
    table = table[table["forecasts"] >= _FEWEST_AHEAD]
    table = table[np.isfinite(table["wape"])]
    if len(table) < 2:
        return None
    ends = table.iloc[[0, -1]]
    near, far = ends["wape"]
    first, last = (
        plural(int(ahead), past.calendar.unit) for ahead in ends["ahead"]
    )
    return (
        f"Errors are {near:.0%} of the actual total {first} ahead and "
        f"{far:.0%} {last} ahead."
    )


def _weak_items(rows: pd.DataFrame) -> str | None:
    """Counts the items on which repeating the last value does better."""
    known = rows.dropna(subset="last")
    if known["item"].nunique() < 2:
        return None
    guess = (known["last"] - known["actual"]).abs().groupby(known["item"])
    own = known["error"].abs().groupby(known["item"])
    worse = int((own.mean() > guess.mean()).sum())
    if not worse:
        return None
    return (
        f"On {worse} of {len(own)} items, repeating the last known value was "
        "closer."
    )


def describe(result, past: _past_rows.Past, model: str) -> list[str]:
    """Explains the forecasts of one model in plain sentences."""
    rows, row, items, months, leads, found = (
        frame[frame["model"] == model]
        for frame in (
            result.rows,
            result.table,
            result.by_item,
            result.by_month,
            result.by_ahead,
            result.checks,
        )
    )
    places = [
        _items(items),
        _weak_items(rows),
        _months(months),
        _distance(past, leads),
    ]
    return [
        _opening(past, rows),
        _size(past, next(row.itertuples())),
        "",
        *trust.lines(found),
        "",
        *(text for text in places if text),
    ]


def _first_place(rows: pd.DataFrame, best: str, second: str) -> str:
    """Says whether the lead of the best forecaster could be luck."""
    keys = ["item", "place", "issued"]
    first = rows[rows["model"] == best].reset_index(drop=True)
    other = rows[rows["model"] == second]
    if not other.duplicated(keys[:2]).any():
        # The two can look at one target from different distances.
        keys = keys[:2]
    other = other.set_index(keys)["forecast"]
    guess = other.reindex(pd.MultiIndex.from_frame(first[keys]))
    found = checks.against(first, pd.Series(guess.to_numpy()))
    if found.status == "better":
        return f"{best} is clearly closer than {second}."
    return f"The lead of {best} over {second} could be luck."


def ranking(result) -> list[str]:
    """Orders the forecasters by their total error."""
    table = result.table
    count = plural(int(table["forecasts"].iloc[0]), "target")
    lines = [f"{len(table)} forecasters on the same {count}:"]
    for place, row in enumerate(table.itertuples(), start=1):
        text = f"{place}. {row.model}: off by {amount(row.mae)} on average"
        if np.isfinite(row.wape):
            text += f", {row.wape:.1%} of the actual total"
        lines.append(text)
    best, second = table["model"].iloc[:2]
    lines += [_first_place(result.rows, best, second), "", f"About {best}:"]
    return lines
