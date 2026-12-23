# SPDX-License-Identifier: SUL-1.0
"""Runs forecasts and sums them up for a conversation."""

from collections import abc
import dataclasses
from typing import Any

import pandas as pd

from falak_ml.assistant import _files
from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.forecast import _auto_engine
from falak_ml.forecast import _auto_report
from falak_ml.forecast import autopilot
from falak_ml.forecast import settings as saved

FILES = {
    "report.txt": "the report, and the trust report with every check",
    "settings.json": "every choice, to repeat or edit the run",
    "changes.csv": "each repaired value, before and after",
    "decisions.csv": "each choice, who made it and why",
    "model.falak": "the trained models, for use in Python",
}
_NEXT = (
    "Tell the user which choices the report lists, and ask whether they are "
    "right. The option changes replaces any of them."
)
_MOST_SERIES = 25


def _files_of(settings: saved.Settings) -> dict[str, str]:
    """Explains each file, and how sure the range is."""
    if settings.calibration_windows:
        words = (
            f"About {_auto_report.level(settings)} of the real values should "
            "land between low and high. These are for one date each, so never "
            "add them up"
        )
    else:
        words = "low and high are empty, as the history is too short for them"
    return {"forecast.csv": f"one row per series and date. {words}", **FILES}


def by_series(rows: pd.DataFrame) -> pd.DataFrame | None:
    """Adds up the dates of each series, if there are several."""
    # The last columns are the date, the forecast and its range.
    *labels, date = rows.columns[:-3]
    if rows[date].nunique() < 2:
        return None
    keys = labels or rows[date].notna()
    groups = rows.groupby(keys, sort=False, dropna=False)["forecast"]
    table = groups.agg(["mean", "sum", "min", "max"])
    table = table.reset_index(drop=not labels)
    return table.sort_values("sum", ascending=False, ignore_index=True)


def shown(rows: pd.DataFrame, start: int = 0) -> dict[str, Any]:
    """Copies the forecast, or a part of it, with a line per series."""
    found = {"forecast": _texts.table(rows, start=start)}
    whole = by_series(rows)
    if whole is not None:
        found["forecast_by_series"] = _texts.table(whole, _MOST_SERIES)
    return found


def _finish(result: autopilot.AutoResult, wanted: str, said) -> dict:
    """Saves everything and describes it."""
    # The last paragraph is a hint for readers of the saved report.
    report = _words.lines(_auto_report.write(result).rpartition("\n\n")[0])
    parts = {"report": report, **shown(result.forecast)}
    # Saving comes last, so that a stopped run has saved nothing.
    folder = _files.save(wanted, result.save, said)
    return {
        "files": _files_of(result.settings),
        "next": _NEXT,
        "from_file": {"folder": folder, **parts},
    }


def _teller(said: abc.Callable[..., None]) -> abc.Callable[[str], None]:
    """Keeps the name of a stage in front of each model that is done."""
    stage = ""

    def tell(text: str) -> None:
        nonlocal stage
        if not text.startswith(" "):
            stage = text
            said(stage)
        else:
            words = " ".join(text.split())
            said(f"{stage}: {words}")

    return tell


def _named(
    changes: abc.Mapping[str, Any] | None, frame: pd.DataFrame
) -> dict[str, Any]:
    """Finds the columns that changes name the way they were shown."""
    found = dict(changes or {})
    for name in ("date", "target", "series"):
        if isinstance(found.get(name), (str, list)):
            found[name] = _words.named(found[name], frame)
    return found


# Each option is one choice of the user.
# pylint: disable-next=too-many-arguments
def forecast(
    source: str,
    horizon: str | int,
    *,
    target: str | list[str] | None,
    date: str | list[str] | None,
    series: str | list[str] | None,
    quality: str,
    changes: abc.Mapping[str, Any] | None,
    sheet: str | None,
    folder: str,
    web: bool,
    said: abc.Callable[..., None],
) -> dict:
    """Forecasts a table with every choice made automatically."""
    frame = _files.read(source, sheet)
    result = autopilot.auto(
        frame,
        horizon,
        target=_words.named(target, frame),
        date=_words.named(date, frame),
        series=_words.named(series, frame),
        quality=quality,
        # Looking for a pretrained model can start a download.
        pretrained=None if web else False,
        change=_named(changes, frame),
        progress=_teller(said),
    )
    return _finish(result, folder, said)


def with_settings(
    source: str,
    settings: str,
    *,
    changes: abc.Mapping[str, Any] | None,
    sheet: str | None,
    folder: str,
    said: abc.Callable[..., None],
) -> dict:
    """Forecasts a table with a saved settings file."""
    frame = _files.read(source, sheet)
    path = _files.unmoved(settings)
    changes = _named(changes, frame)
    # Explains unknown names. Some of them are other options of advanced.
    chosen = {**dataclasses.asdict(saved.Settings.load(path)), **changes}
    lost = _auto_engine.missing(frame, saved.read(chosen))
    sheets = _files.sheets(source) if lost else []
    if len(sheets) > 1:
        raise ValueError(
            f"{lost}. If the rows are on another sheet, pass one of {sheets} "
            "as sheet"
        )
    result = autopilot.advanced(frame, path, progress=_teller(said), **changes)
    return _finish(result, folder, said)
