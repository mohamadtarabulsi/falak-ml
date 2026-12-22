# SPDX-License-Identifier: SUL-1.0
"""Describes a table before anything is trained on it."""

import pandas as pd

from falak_ml.assistant import _files
from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.assistant import access
from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _auto_report
from falak_ml.forecast import cleaning
from falak_ml.forecast._cleaning_work import day
from falak_ml.forecast._plain_words import unit
from falak_ml.tables import _columns

_EXAMPLES = 3
_MOST_COLUMNS = 100
_LONGEST = 1000
_DATELESS = (
    "Without dates, predict_column can still fill the blanks of one column "
    "from the others."
)


def _described(frame: pd.DataFrame) -> pd.DataFrame:
    """Lists each column with its kind, gaps and some entries."""
    rows = []
    for name in frame:
        values = frame[name]
        # The public function stops at tables without a useful input.
        # pylint: disable-next=protected-access
        kind = _columns._role(name, values, files=True)
        written = values.astype(str)
        blank = values.isna() | written.str.strip().eq("")
        # Lists can't be compared, but their texts can.
        different = values[~blank & ~written.duplicated()]
        rows.append(
            {
                "column": name,
                "read_as": kind.role,
                "remark": kind.note,
                "blank": int(blank.sum()),
                "different": len(different),
                "examples": " | ".join(
                    str(_texts.cell(value))[:30]
                    for value in different[:_EXAMPLES]
                ),
            }
        )
    return pd.DataFrame(rows)


def _dates(clean: cleaning.CleanData) -> list[str]:
    """Describes the calendar, missing values and the rows for the future."""
    data, freq = clean.data, clean.freq
    past = data.loc[data["y"].notna(), "ds"]
    name = str(freq).partition("-")[0]
    period = _auto_dates.PERIODS.get(name, f"step of {freq}")
    shut = _auto_dates.closed(data, freq)
    notes = [*_auto_dates.absent(clean, shut), *_auto_dates.skipped(shut)]
    lines = [
        f"One value per {period} from {day(past.min())} to {day(past.max())}.",
        *(f"{note}." for note in notes),
    ]
    ahead = data.loc[data["ds"] > past.max(), "ds"].nunique()
    if ahead:
        lines.append(
            f"{ahead} later dates have no value yet. Their other columns can "
            "serve as inputs known ahead."
        )
    return lines


def _reach(plan: _auto_plan.Plan, data: pd.DataFrame) -> str:
    """Says how far ahead a forecast can look."""
    plan.put("horizon", 1, "the shortest")
    freq = plan.values["freq"]
    data = _auto_plan.history(plan, data, False)
    usual, _ = _auto_plan.usual_length(data, freq)
    most = _auto_plan.reach(usual)
    if not most:
        days = f"{usual} {unit(usual, freq)}"
        return f"A history of {days} is too short for a forecast."
    days = f"{most:,} {unit(most, freq)}"
    return f"The history is long enough for a horizon of up to {days}."


def _roles(plan: _auto_plan.Plan) -> list[str]:
    """Says which columns a forecast would use, and why."""
    titles = {
        "date": "Dates",
        "target": "Column to forecast",
        "series": "One forecast for each",
        "combine": "Rows of one period are combined by",
    }
    lines = []
    for name, title in titles.items():
        value, reason = plan.values[name], plan.reasons[name]
        if isinstance(value, list):
            value = ", ".join(value)
        if value:
            lines.append(f"{title}: {value} ({reason}).")
        elif name == "series":
            lines.append(f"One series ({reason}).")
    return lines


def _plan(
    frame: pd.DataFrame, named: dict[str, str | list[str]]
) -> tuple[list[str], list[str]]:
    """Tries the choices of an automatic forecast without training.

    Args:
        frame: Source table.
        named: Columns that the user named, by their role.

    Returns:
        What a forecast would use, and the problems in the rows.
    """
    plan = _auto_plan.Plan(fixed=named)
    clean, skipped = _auto_plan.rows(plan, frame)
    count = clean.data["unique_id"].nunique()
    lines = [*_roles(plan), f"{count:,} series.", *_dates(clean)]
    lines.append(_reach(plan, clean.data))
    counts = clean.changes.groupby("reason", sort=False).size()
    problems = [
        f"{count:,} x {reason}. A forecast repairs this."
        for reason, count in counts.items()
    ]
    names = plan.values["date"], plan.values["target"]
    notes = _auto_report.named(clean.notes, *names)
    problems += [f"{note}." for note in notes]
    problems += [
        f"{row.unique_id}: {row.finding}."
        for row in clean.findings.itertuples()
    ]
    problems += [f"{name}: {reason}." for name, reason in skipped.items()]
    return lines, problems


def _advice(source: str, sheet: str | None, columns: pd.DataFrame) -> list[str]:
    """Says where the dates could be, or what to do without them."""
    lines = [_files.unread(source, sheet)]
    if len(columns) and "date" not in set(columns["read_as"]):
        lines.append(_DATELESS)
    return [line for line in lines if line]


def look(
    source: str,
    target: str | list[str] | None,
    sheet: str | None,
    *,
    date: str | list[str] | None = None,
    series: str | list[str] | None = None,
) -> dict:
    """Reads a table and tells what a forecast would make of it."""
    frame = _files.read(source, sheet)
    lines = [f"{len(frame):,} rows and {frame.shape[1]:,} columns."]
    problems, question = [], None
    named = {"target": target, "date": date, "series": series}
    named = {
        role: _words.named(names, frame)
        for role, names in named.items()
        if names is not None
    }
    try:
        found, problems = _plan(frame, named)
        lines += found
    except ValueError as error:
        question = str(error)
    if len(problems) > 20:
        problems = [*problems[:20], f"{len(problems) - 20:,} more."]
    if problems:
        lines += ["Please check:", *(f"- {text}" for text in problems)]
    typed = _columns.convert(frame)
    described = _described(typed)
    if question:
        lines += ["Not ready for a forecast:", question]
        lines += _advice(source, sheet, described)
    found = {
        "file": _words.plain(source, access.LONGEST_PATH),
        # Names of columns can hold line breaks.
        "report": "\n".join(_words.plain(line, _LONGEST) for line in lines),
        "columns": _texts.table(described, _MOST_COLUMNS),
        "first_rows": _texts.table(typed, 5),
    }
    # The report and the columns speak for all rows, so nothing is missing.
    found["first_rows"].pop("note", None)
    if sheets := _files.sheets(source):
        found["sheets"] = _texts.table(pd.DataFrame({"sheet": sheets}))
    return {"from_file": found}
