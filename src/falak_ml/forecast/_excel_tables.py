# SPDX-License-Identifier: SUL-1.0
"""Arrange the contents of a spreadsheet report in tables and sentences."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast._cleaning_work import day
from falak_ml.forecast._excel_contents import Contents, VALUES

ALL = "All series"


def _titled(names) -> list[str]:
    """Writes column names as a header."""
    return [str(name).replace("_", " ").capitalize() for name in names]


def _labeled(contents: Contents, ids: pd.Series) -> pd.DataFrame:
    """Returns the columns that name the series of each row."""
    labels = contents.labels.reindex(ids).reset_index(drop=True)
    return labels.set_axis(_titled(labels.columns), axis=1)


def forecast(contents: Contents) -> pd.DataFrame:
    """Lists the forecast, one row per series and date."""
    rows = contents.forecast
    names = VALUES if contents.ranged else VALUES[:1]
    table = pd.concat(
        [_labeled(contents, rows["unique_id"]), rows[["ds", *names]]], axis=1
    )
    return table.rename(
        columns={"ds": "Date"} | dict(zip(names, _titled(names)))
    )


def by_date(contents: Contents) -> pd.DataFrame:
    """Puts one series in each row and one date in each column."""
    wide = contents.forecast.pivot(
        index="unique_id", columns="ds", values="forecast"
    )
    order = wide.sum(axis=1).sort_values(ascending=False, kind="stable").index
    wide = wide.loc[order]
    labels = _labeled(contents, pd.Series(order))
    if len(wide) > 1:
        wide = pd.concat([wide.sum(min_count=1).to_frame(ALL).T, wide])
        first = pd.DataFrame([[ALL] + [None] * (labels.shape[1] - 1)])
        first = first.set_axis(labels.columns, axis=1)
        labels = pd.concat([first, labels], ignore_index=True)
    totals = wide.sum(axis=1).rename("Total").reset_index(drop=True)
    return pd.concat([labels, totals, wide.reset_index(drop=True)], axis=1)


def _errors(past: pd.DataFrame, keys, simple: str) -> pd.DataFrame:
    """Sums up the forecasts of past dates in groups."""
    rows = past.assign(
        miss=(past["actual"] - past["prediction"]).abs(),
        simple_miss=(past["actual"] - past["simple"]).abs(),
        size=past["actual"].abs(),
        over=past["prediction"] - past["actual"],
    )
    groups = rows.groupby(keys, sort=False)
    sums = groups[["size", "miss", "simple_miss", "over"]].sum()
    size = sums["size"].replace(0, np.nan)
    guess = groups["simple_miss"].mean()
    return pd.DataFrame(
        {
            "Average actual": groups["actual"].mean(),
            "Average forecast": groups["prediction"].mean(),
            "Average miss": groups["miss"].mean(),
            "Miss in %": sums["miss"] / size,
            f"Average miss of repeating {simple}": guess,
            "Less miss than that": 1
            - groups["miss"].mean() / guess.where(guess > 0),
            "Too high (+) or too low (-)": sums["over"] / size,
        }
    )


SHARES = ("Miss in %", "Less miss than that", "Too high (+) or too low (-)")


def by_series(contents: Contents) -> pd.DataFrame:
    """Scores the forecasts of past dates for each series."""
    past = contents.past
    table = _errors(past, "unique_id", contents.simple)
    dates = past.groupby("unique_id")["origin"].nunique()
    table.insert(0, "Forecasts tested", dates)
    size = past["actual"].abs().groupby(past["unique_id"]).sum()
    table = table.loc[size.sort_values(ascending=False, kind="stable").index]
    labels = _labeled(contents, table.index.to_series())
    return pd.concat([labels, table.reset_index(drop=True)], axis=1)


def by_month(contents: Contents) -> pd.DataFrame:
    """Scores the forecasts of past dates for each month."""
    past, name = contents.past.sort_values("ds"), "Month"
    if pd.api.types.is_datetime64_any_dtype(past["ds"]):
        keys = past["ds"].dt.tz_localize(None).dt.to_period("M").dt.start_time
    else:
        keys, name = past["origin"], "First step"
    table = _errors(past, keys.rename(name), contents.simple)
    return table.reset_index()


def _compared(contents: Contents) -> str:
    """Compares the total with as many periods right before."""
    count = len(contents.total)
    history = contents.history
    total = contents.total["forecast"].sum()
    text = f"The total is {plain.number(total)}"
    if history is None:
        return f"{text}."
    recent = history.groupby("unique_id").tail(count)
    recent = recent[recent["unique_id"].isin(contents.labels.index)]
    if len(recent) != count * len(contents.labels):
        return f"{text}."
    before = recent["y"].sum()
    share = f", {plain.percent(total / before - 1)}" if before > 0 else ""
    side = "more" if total >= before else "less"
    if not share:
        return (
            f"{text}, after {plain.number(before)} in the {count} periods "
            "before."
        )
    return (
        f"{text}{share} {side} than in the {count} periods before "
        f"({plain.number(before)})."
    )


def _tested(contents: Contents) -> list[str]:
    """Sums up the forecasts of past dates."""
    past = contents.past
    if past is None:
        return []
    row = _errors(past, np.zeros(len(past)), contents.simple).iloc[0]
    count = past["origin"].nunique()
    dates = "1 past date" if count == 1 else f"{count} past dates"
    miss, share = row["Average miss"], row["Miss in %"]
    text = (
        f"In tests on {dates} the forecast missed by {plain.number(miss)} on "
        "average"
    )
    if np.isfinite(share):
        text += f", {plain.percent(share)} of the usual size"
    lines = [f"{text}."]
    return lines + _against(row["Less miss than that"], contents.simple)


def _against(gain: float, simple: str) -> list[str]:
    """Compares the average miss with that of the simple rule."""
    if not np.isfinite(gain):
        return []
    side = "less" if gain > 0 else "more"
    size = f"{plain.percent(gain)} {side} than"
    if abs(gain) < 1e-9:
        size = "the same as"
    lines = [f"That is {size} repeating {simple}."]
    if gain < 1e-9:
        lines.append("So that simple rule is the safer choice here.")
    return lines


def _added(contents: Contents) -> list[str]:
    """Says when nothing but the ranges of the series is known."""
    several = len(contents.labels) > 1
    if contents.level is not None or not contents.ranged or not several:
        return []
    return [
        "The range of the total adds up the ranges of all series, so it is "
        "wider than needed."
    ]


def summary(contents: Contents) -> list[str]:
    """Explains the forecast in a few sentences."""
    dates = contents.total["ds"]
    count = len(contents.labels)
    series = "1 series" if count == 1 else f"{count:,} series"
    lines = [
        f"Forecast for {day(dates.iloc[0])} to {day(dates.iloc[-1])}, {series}",
        _compared(contents),
    ]
    if contents.report:
        return [*lines, *_added(contents), "", *contents.report[2:]]
    lines += _tested(contents)
    if contents.ranged and contents.level:
        lines.append(
            f"Low and high are meant to hold {contents.level:.0%} of outcomes."
        )
    elif not contents.ranged:
        lines.append(
            "There is no range. Fit with calibration_windows to get one."
            if contents.past is not None
            else "There is no range."
        )
    return lines + _added(contents)


def choices(contents: Contents) -> pd.DataFrame:
    """Lists every choice with its reason."""
    return contents.choices.set_axis(_titled(contents.choices.columns), axis=1)


def changes(contents: Contents) -> pd.DataFrame:
    """Lists every repair of the data."""
    names = {"unique_id": "Series", "ds": "Date"}
    table = contents.changes.rename(columns=names).reset_index(drop=True)
    return table.set_axis(_titled(table.columns), axis=1)


def checks(contents: Contents) -> pd.DataFrame:
    """Lists the checks of the trust report."""
    return contents.checks.set_axis(_titled(contents.checks.columns), axis=1)
