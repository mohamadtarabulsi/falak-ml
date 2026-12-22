# SPDX-License-Identifier: SUL-1.0
"""Check a file of past forecasts against what really happened."""

from collections import abc
import dataclasses
import os

import pandas as pd

from falak_ml import _folder
from falak_ml.forecast import _past_checks
from falak_ml.forecast import _past_columns
from falak_ml.forecast import _past_combine
from falak_ml.forecast import _past_dates
from falak_ml.forecast import _past_report
from falak_ml.forecast import _past_rows
from falak_ml.forecast import _past_twice
from falak_ml.forecast import _past_words
from falak_ml.forecast import _trust_checks
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.data import read_data

_KEYS = ["item", "place", "issued"]


@dataclasses.dataclass(frozen=True, eq=False)
class ForecastCheck:
    """What a file of past forecasts was worth.

    Print it to read the report.

    Attributes:
        table: One row per forecaster, best first. mae is the average miss,
            bias the average of forecast minus actual, and wape and
            bias_share are the same as shares of the actual total. error is
            the total miss, in money if prices are known. better_than_last
            and better_than_season are the shares of the error of those
            guesses that the forecasts avoid, with every forecast date
            counting the same.
        checks: One row per forecaster and check with its status (pass, fail
            or not checked), the finding and the next step.
        by_item: Errors of each item, the most costly first.
        by_month: Errors of each month in order.
        by_ahead: Errors by the number of periods ahead.
        rows: Every scored forecast with its outcome and the simple guesses.
        notes: How the file was read and what was left out.
    """

    table: pd.DataFrame
    checks: pd.DataFrame
    by_item: pd.DataFrame
    by_month: pd.DataFrame
    by_ahead: pd.DataFrame
    rows: pd.DataFrame
    notes: tuple[str, ...]
    _text: tuple[str, ...] = dataclasses.field(default=(), repr=False)

    @property
    def failures(self) -> tuple[str, ...]:
        """Names of the failed checks, with the forecaster if several."""
        failed = self.checks[self.checks["status"] == _trust_checks.FAIL]
        if len(self.table) == 1:
            return tuple(failed["check"])
        return tuple(failed["model"] + ": " + failed["check"])

    def report(self) -> str:
        """Explains the result in plain sentences."""
        lines = list(self._text)
        if self.notes:
            lines += ["", *(f"Note: {note}." for note in self.notes)]
        return "\n".join(lines)

    def __str__(self):
        return self.report()

    def save(self, folder: str | os.PathLike) -> None:
        """Writes the report and every table into a new folder."""
        _folder.write(
            folder,
            {
                "report.txt": self.report(),
                "forecasters.csv": self.table,
                "checks.csv": self.checks,
                "by_item.csv": self.by_item,
                "by_month.csv": self.by_month,
                "by_ahead.csv": self.by_ahead,
                "rows.csv": self.rows,
            },
        )


def _times(rows: pd.DataFrame, unit: str) -> str:
    """Says how far ahead each forecaster usually forecasts."""
    usual = rows.groupby("model", sort=False)["ahead"].median()
    leads = (
        f"{model} {_past_words.plural(int(ahead), unit)}"
        for model, ahead in usual.items()
    )
    return _past_words.listed(leads)


def _comparable(
    rows: pd.DataFrame, unit: str, notes: list[str]
) -> pd.DataFrame:
    """Keeps the targets that every forecaster has a forecast for.

    Forecasts of one target count as equal if they were made in the same
    period, or if each forecaster has a single one.
    """
    count = rows["model"].nunique()
    if count == 1:
        return rows
    shared = rows.groupby(_KEYS)["model"].transform("size") == count
    alone = ~rows.duplicated(["model", "item", "place"], keep=False)
    makers = rows[alone].groupby(["item", "place"])["model"].transform("size")
    loose = makers.reindex(rows.index) == count
    if loose.sum() > 2 * shared.sum():
        notes.append(
            "The forecasters did not forecast at the same time, but usually "
            f"{_times(rows[loose], unit)} ahead. A later forecast can know more"
        )
        shared = loose
    if not shared.any():
        raise ValueError(
            "The forecasters have no target in common, so they can't be "
            "ranked. Check them one at a time"
        )
    if not shared.all():
        notes.append(
            f"Left out {(~shared).sum():,} forecasts of targets that not "
            "every forecaster has"
        )
    return rows[shared].reset_index(drop=True)


def _guessed(rows: pd.DataFrame) -> dict[str, dict]:
    """Compares each forecaster with the simple guesses."""
    return {
        model: {
            name: _past_checks.against(group, group[name])
            for name in ("last", "season")
        }
        for model, group in rows.groupby("model")
    }


def _board(rows: pd.DataFrame, level: float | None, guessed) -> pd.DataFrame:
    """Summarizes each forecaster, the smallest total error first."""
    table = _past_report.totals(rows, ["model"]).drop(columns="share_of_error")
    for name in ("last", "season"):
        found = [guessed[model][name] for model in table["model"]]
        table[f"better_than_{name}"] = [
            float("nan") if row is None else row["skill"] for row in found
        ]
    if {"lower", "upper"}.issubset(rows):
        given = rows.dropna(subset=["lower", "upper"])
        inside = given["actual"].between(given["lower"], given["upper"])
        shares = inside.groupby(given["model"]).mean()
        table["held"] = table["model"].map(shares)
        table["claimed"] = level
    return table.sort_values("error", kind="stable", ignore_index=True)


def _judged(past: _past_rows.Past, models, guessed) -> pd.DataFrame:
    """Lists the checks of every forecaster."""
    lines = []
    for model in models:
        rows = past.rows[past.rows["model"] == model]
        late = past.late.get(model, 0)
        for line in _past_checks.judge(past, rows, late, guessed[model]):
            lines.append({"model": model, **dataclasses.asdict(line)})
    return pd.DataFrame(lines)


def _result(past: _past_rows.Past, price: str | None) -> ForecastCheck:
    """Computes every table and writes the report from them."""
    if price is not None and not past.priced:
        raise ValueError(f"Some forecasts have no number in {price!r}")
    notes = list(past.notes)
    past = dataclasses.replace(
        past, rows=_comparable(past.rows, past.calendar.unit, notes)
    )
    rows = past.rows
    guessed = _guessed(rows)
    table = _board(rows, past.level, guessed)
    result = ForecastCheck(
        table,
        _judged(past, table["model"], guessed),
        _past_report.by_item(rows),
        _past_report.by_month(rows),
        _past_report.by_ahead(rows),
        rows.drop(columns=["last_place", "trend", "drift"]),
        tuple(notes),
    )
    text = _past_report.describe(result, past, table["model"].iat[0])
    if len(table) > 1:
        text = _past_report.ranking(result) + text
    return dataclasses.replace(result, _text=tuple(text))


def _told(found: _past_columns.Columns, table: str) -> str:
    """Says which column was read as what."""
    parts = [f"{name!r} as {part}" for part, name in found.names.items()]
    if found.items:
        parts.append(f"{_past_words.listed(map(repr, found.items))} as item")
    read = ", ".join(parts)
    return f"In {table}, read {read}"


def _has(frame: pd.DataFrame, name: str | abc.Sequence[str]) -> bool:
    names = [name] if isinstance(name, str) else name
    return set(names).issubset(frame.columns)


def one_table(frame, chosen, notes):
    """Reads forecasts and outcomes that stand side by side."""
    found = _past_columns.find(frame, chosen, ("date", "actual", "forecast"))
    notes.append(_told(found, "the table"))
    written = _past_dates.written((frame, found.names))
    table = _past_rows.read_forecasts(frame, found, notes, written)
    return table, _past_twice.outcomes(table, notes), found


def _sides(frame, other, chosen):
    """Splits the chosen names between the table of forecasts and the other."""
    second = {
        key: name
        for key, name in chosen.items()
        if key == "actual"
        or key in ("date", "item", "price")
        and _has(other, name)
    }
    first = {
        key: name
        for key, name in chosen.items()
        if key not in second or key != "actual" and _has(frame, name)
    }
    return first, second


def _two_tables(frame, other, chosen, notes, combine):
    """Reads forecasts and outcomes that come in separate tables."""
    first, second = _sides(frame, other, chosen)
    found = _past_columns.find(frame, first, ("date", "forecast"))
    truth = _past_columns.find(other, second, ("date", "actual"))
    items, others = _past_columns.shared(found.items, truth.items)
    found = dataclasses.replace(found, items=items)
    split = [name for name in truth.items if name not in others]
    truth = dataclasses.replace(truth, items=others)
    notes.append(_told(found, "the forecasts"))
    notes.append(_told(truth, "the actuals"))
    dated = _past_dates.settle(frame, found.names, other, truth.names, notes)
    other = _past_dates.settle(other, truth.names, frame, found.names, notes)
    frame = dated
    written = _past_dates.written((frame, found.names), (other, truth.names))
    table = _past_rows.read_forecasts(frame, found, notes, written)
    known = _past_rows.read_actuals(other, truth, notes, written)
    loose = {key: name for key, name in second.items() if key != "item"}
    parts = _past_columns.find(other, loose, ()).items
    parts = [name for name in parts if name not in others]
    known = _past_twice.without_parts(known, other[parts], notes)
    _past_combine.check_split(known, split, combine)
    if combine is not None:
        known = _past_twice.once(known, other, notes)
    return table, known, found


def _loaded(data: DataSource) -> pd.DataFrame:
    """Reads a table without its empty rows."""
    frame = read_data(data).dropna(how="all").reset_index(drop=True)
    if frame.empty:
        raise ValueError("The table has no rows")
    return frame


def _read(frame, actuals, chosen, notes, combine):
    """Reads the forecasts and the outcomes from one table or from two."""
    if actuals is not None:
        return _two_tables(frame, _loaded(actuals), chosen, notes, combine)
    if combine is not None:
        raise ValueError("Combining needs the actuals in a second table")
    return one_table(frame, chosen, notes)


def check_forecasts(
    forecasts: DataSource,
    actuals: DataSource | None = None,
    *,
    date: str | None = None,
    item: str | abc.Sequence[str] | None = None,
    forecast: str | abc.Sequence[str] | None = None,
    actual: str | None = None,
    made: str | None = None,
    ahead: str | int = 1,
    model: str | None = None,
    lower: str | None = None,
    upper: str | None = None,
    level: float | None = None,
    price: str | None = None,
    combine: str | None = None,
    freq: str | None = None,
    season: int | None = None,
) -> ForecastCheck:
    """Compares past forecasts from any tool or person with the outcomes.

    Columns are found by their usual names, such as Date, SKU, Forecast and
    Actual. Name a column yourself when that fails.

    Args:
        forecasts: Table or file with one row per forecast.
        actuals: Table or file with the outcomes, or None if they are in the
            same table. Include outcomes from before the first forecast, so
            that the simple guesses have something to repeat.
        date: Column with the period that is forecast.
        item: Column, or columns, that name what is forecast.
        forecast: Column with the forecast. Pass several to compare them.
        actual: Column with the outcome.
        made: Column with the date on which each forecast was made. Without
            it, forecasts count as made ahead periods before their target.
        ahead: Column with the number of periods between forecast and target,
            or one number for all rows. Only used without made.
        model: Column with the name of the forecaster.
        lower: Column with the lower end of a range.
        upper: Column with the upper end of a range.
        level: Share of outcomes that the ranges claim to hold, such as 0.8.
        price: Column with the value of one unit. Errors are then ranked by
            money instead of units.
        combine: How to turn several actuals into one for each period of the
            forecasts, if they are in a second table. Use "sum" for daily
            sales and weekly forecasts, or mean, last, first, min or max.
        freq: Pandas frequency of the dates. Worked out by default.
        season: Periods in one season. By default a week for days, a year for
            weeks, months and quarters, and a day for hours.

    Returns:
        A report with tables by forecaster, item, month and distance.

    Raises:
        ValueError: Columns, dates or items that can't be matched, several
            forecasts for one target and distance, actuals of shorter periods
            than the forecasts without combine, or no usable row.
    """
    if level is not None and not 0 < level < 1:
        raise ValueError("Expected level strictly between zero and one")
    lead = ahead if isinstance(ahead, int) else 1
    chosen = {
        "date": date,
        "item": item,
        "forecast": forecast,
        "actual": actual,
        "made": made,
        "ahead": None if isinstance(ahead, int) else ahead,
        "model": model,
        "lower": lower,
        "upper": upper,
        "price": price,
    }
    chosen = {key: name for key, name in chosen.items() if name is not None}
    notes: list[str] = []
    frame = _loaded(forecasts)
    table, known, found = _read(frame, actuals, chosen, notes, combine)
    name = found.names["date"]
    with _past_dates.doubted(notes):
        if actuals is not None:
            known, freq = _past_combine.fit(
                table, known, name, freq, combine, notes
            )
            known = _past_twice.outcomes(known, notes)
        past = _past_rows.prepare(
            table,
            known,
            ahead=lead,
            freq=freq,
            season=season,
            closing=_past_columns.closing(name),
            level=found.level if level is None else level,
            notes=notes,
        )
    return _result(past, price)
