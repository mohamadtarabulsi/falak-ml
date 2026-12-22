# SPDX-License-Identifier: SUL-1.0
"""Compares forecasts made in the past with what happened."""

from collections import abc
import dataclasses
import json
from typing import Any

import pandas as pd

from falak_ml.assistant import _files
from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _auto_table
from falak_ml.forecast import _calendar_guess
from falak_ml.forecast import _column_roles
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _past_dates
from falak_ml.forecast import _table_layout
from falak_ml.forecast import past_forecasts
from falak_ml.forecast import settings as saved

FILES = {
    "report.txt": "the report with every check",
    "rows.csv": "each forecast beside the real value and the simple guesses",
    "by_item.csv": "the errors of each item, and by_month.csv and by_ahead.csv",
    "forecasters.csv": "one row per forecaster, best first",
    "checks.csv": "each check with its status and the next step",
}
_SOLD_OUT = (
    "Sales of days that sold out count as they are, so a good forecast of the "
    "demand looks too high on them. Tell the user."
)
_COPY = (
    "This table looks like a forecast of Falak ML. Pass the folder of that "
    "forecast instead, since only its settings say when it was made."
)
# Repairs that can't hide a real surprise.
_REPAIRS = ("duplicates", "codes", "unfinished")
# Settings of a forecast that say how to read the table.
_READING = ("date", "target", "series", "freq", "combine", "empty")
# What a table with real values can call the date, target and series.
_PARTS = {"date": "date", "actual": "target", "item": "series"}
_MADE = "first date"
_WEEK = "week ending"
_SHOWN = 5


def _found(value: str | list[str], *frames: pd.DataFrame) -> str | list[str]:
    """Finds the columns that the model named in one of the tables."""
    for frame in frames:
        names = _words.named(value, frame)
        if all(name in frame for name in _column_roles.many(names)):
            return names
    return value


def _check_names(real: pd.DataFrame, keys: abc.Mapping[str, Any]) -> None:
    """Asks for the columns that have another name than in the forecast.

    Raises:
        ValueError: If the real values lack a column.
    """
    _table_layout.check_header(real)
    lost, wanted = {}, []
    for part, name in _PARTS.items():
        for column in _column_roles.many(keys[name]):
            if column not in real and column != _column_roles.COUNT:
                lost[part] = "..."
                wanted.append(f"{column!r} ({part})")
    if lost:
        names = ", ".join(wanted)
        raise ValueError(
            f"The real values have no column {names}. Their columns are "
            f"{list(real)}. Say which one holds each, as in "
            f"columns={json.dumps(lost)}"
        )


def _single(rows: pd.DataFrame, plan, cleaned: pd.DataFrame) -> pd.DataFrame:
    """Prepares real values that are not added up to periods yet.

    The check needs them to see which periods they cover in full.
    """
    rows = rows[rows["unique_id"].notna()]
    if "duplicates" in plan.values["fix"]:
        rows = rows.drop_duplicates()
    freq, none = plan.values["freq"], pd.Series(dtype=object)
    rows = rows.assign(ds=_past_dates.dates(rows, "ds", [], none))
    if _frequencies.spacing(freq) <= pd.Timedelta(1, "D"):
        # The table of periods leaves out the day that is not over yet.
        labels = _calendar_guess.label(rows["ds"], freq)
        rows = rows[labels.isin(cleaned["ds"])]
    return rows


def _fixed(
    real: pd.DataFrame, settings: saved.Settings, given: abc.Mapping[str, Any]
) -> dict[str, Any]:
    """Says how the forecast read its table, with the names of the new one."""
    fixed = {name: getattr(settings, name) for name in _READING}
    for part, value in given.items():
        if part not in _PARTS:
            raise ValueError(
                f"Falak ML knows the column {part!r} of its own forecasts. For "
                f"the real values, columns can name {list(_PARTS)}"
            )
        fixed[_PARTS[part]] = _words.named(value, real)
    _check_names(real, fixed)
    return fixed


def _happened(
    guess: pd.DataFrame,
    real: pd.DataFrame,
    settings: saved.Settings,
    given: abc.Mapping[str, Any],
    notes: list[str],
) -> tuple[_auto_table.Names, pd.DataFrame, abc.Mapping[str, Any]]:
    """Reads the real values the way the forecast read its table."""
    fixed = _fixed(real, settings, given)
    dates = _column_roles.many(fixed["date"])
    if len(dates) == 1:
        own = {"date": guess.columns[-4]}
        real = _past_dates.settle(real, {"date": dates[0]}, guess, own, notes)
    plan = _auto_plan.Plan(fixed={**fixed, "stock": None}, repairs=_REPAIRS)
    cleaned = _auto_plan.rows(plan, real)[0]
    keys = {name: plan.values[name] for name in ("date", "target", "series")}
    counted = _auto_table.counted(real, keys["target"])
    rows, names = _auto_table.shape(counted, **keys)
    if plan.values["combine"]:
        rows = _single(rows, plan, cleaned.data)
    else:
        rows = cleaned.data.dropna(subset="y")
    # Only the reading of the dates can go wrong without a sign.
    notes += [
        note.replace(" in ds ", f" in {names.date} ")
        for note in cleaned.notes
        if note.startswith("Read") and " in ds " in note
    ]
    # Copies are gone by now, so equal rows are separate sales.
    rows = names.restore(rows[["unique_id", "ds", "y"]])
    return names, rows.assign(row=rows.index), plan.values


def _own(
    guess: pd.DataFrame,
    real: pd.DataFrame,
    settings: saved.Settings,
    given: abc.Mapping[str, Any],
    options: abc.Mapping[str, Any],
) -> past_forecasts.ForecastCheck:
    """Checks a forecast that Falak made, whose settings say how to read it."""
    if options:
        extra = ", ".join(options)
        raise ValueError(
            f"Falak ML knows {extra} of its own forecasts. Leave that out"
        )
    notes: list[str] = []
    names, happened, chosen = _happened(guess, real, settings, given, notes)
    freq, combine = chosen["freq"], chosen["combine"]
    if isinstance(freq, int):
        raise ValueError(
            "Checks need dates, and this forecast counts rows. Compare the "
            "columns of forecast.csv with the real values yourself"
        )
    items = list(names.labels)
    # The table of a forecast ends with its date, value and range.
    if len(guess.columns) != len(items) + 4:
        raise ValueError(
            f"The forecast has the columns {list(guess)}, but the real values "
            f"name their series by {items}. Both need the same ones"
        )
    # Weeks that Falak ML adds up are named by their last day.
    weekly = combine and freq.startswith("W")
    date = _WEEK if weekly else names.date
    guess = guess.set_axis([*items, date, *guess.columns[-3:]], axis=1)
    # All series are forecast from the last date of the whole table.
    guess[_MADE] = pd.to_datetime(guess[date]).min()
    happened = happened.set_axis([*items, date, names.target, "row"], axis=1)
    ranged = guess["low"].notna().any()
    result = past_forecasts.check_forecasts(
        guess,
        happened,
        date=date,
        item=items or None,
        forecast="forecast",
        actual=names.target,
        made=_MADE,
        lower="low" if ranged else None,
        upper="high" if ranged else None,
        level=settings.level if ranged else None,
        combine=combine,
        freq=freq,
    )
    return dataclasses.replace(result, notes=(*notes, *result.notes))


def _foreign(guess, real, given, options) -> past_forecasts.ForecastCheck:
    """Checks forecasts of any program or person."""
    frames = [guess] if real is None else [guess, real]
    chosen = {
        part: _found(name, *(frames[::-1] if part == "actual" else frames))
        for part, name in given.items()
    }
    return past_forecasts.check_forecasts(guess, real, **chosen, **options)


def _real(
    source: str, actuals: str | None, sheet: str | None
) -> pd.DataFrame | None:
    """Reads the real values if they are not beside the forecasts."""
    if actuals or sheet:
        return _files.read(actuals or source, sheet)
    return None


def _summary(result: past_forecasts.ForecastCheck) -> dict[str, Any]:
    """Shows the report, the items with most error and the largest misses."""
    report = _words.for_tools(result.report())
    parts = {"report": _words.lines(report)}
    several = len(result.table) > 1
    if several:
        parts["forecasters"] = _texts.table(result.table)
    if result.by_item["item"].nunique() > 1:
        parts["by_item"] = _texts.table(result.by_item)
    names = ["model"] * several + ["item", "ds", "forecast", "actual", "error"]
    order = result.rows["loss"].sort_values(ascending=False, kind="stable")
    worst = result.rows.loc[order.index[:_SHOWN], names]
    parts["largest_misses"] = _texts.table(worst)
    return parts


# Each option is one choice of the user.
# pylint: disable-next=too-many-arguments
def check(
    source: str,
    actuals: str | None,
    settings: str | None,
    *,
    columns: abc.Mapping[str, str | list[str]] | None,
    options: abc.Mapping[str, Any],
    sheet: str | None,
    actuals_sheet: str | None,
    folder: str,
    said: abc.Callable[..., None],
) -> dict:
    """Scores past forecasts against real values.

    Args:
        source: Table with the forecasts.
        actuals: Table with the real values, if they are in another file.
        settings: Settings file of the forecast, if Falak made it.
        columns: Names of the columns that can't be found by themselves.
        options: Other options of check_forecasts, for foreign forecasts. None
            means that the user did not choose.
        sheet: Excel sheet with the forecasts.
        actuals_sheet: Excel sheet with the real values, of the file with the
            forecasts if there is no other one.
        folder: New folder for the results.
        said: Receives the current step.
    """
    if settings:
        # A forecast has no sheets, so the name is one of the real values.
        sheet, actuals_sheet = None, actuals_sheet or sheet
    guess = _files.read(source, sheet)
    real = _real(source, actuals, actuals_sheet)
    said("Comparing the forecasts with what happened")
    answer = {"files": FILES}
    options = {
        name: value for name, value in options.items() if value is not None
    }
    if settings:
        chosen = saved.Settings.load(_files.unmoved(settings))
        result = _own(guess, real, chosen, columns or {}, options)
        if chosen.stock:
            answer["next"] = _SOLD_OUT
    else:
        result = _foreign(guess, real, columns or {}, options)
        if list(guess.columns[-3:]) == ["forecast", "low", "high"]:
            answer["next"] = _COPY
    parts = _summary(result)
    done = _files.save(folder, result.save, said)
    return {**answer, "from_file": {"folder": done, **parts}}
