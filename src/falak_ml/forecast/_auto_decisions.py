# SPDX-License-Identifier: SUL-1.0
"""Lists the decisions behind an automatic forecast, each with its reason."""

import pandas as pd

from falak_ml.forecast import _auto_report

_TITLES = {
    "horizon": "How far ahead",
    "date": "Dates",
    "target": "Column to forecast",
    "series": "One forecast for each",
    "freq": "Length of a period",
    "combine": "Rows of one period are combined by",
    "empty": "Value of periods without rows",
    "stock": "Stock left at the end of a day",
    "fix": "Repairs",
    "known": "Inputs known ahead",
    "past": "Inputs known up to today",
    "static": "Fixed facts about a series",
    "categorical": "Fixed labels of a series",
    "max_gap": "Longest pause that is filled in, in periods",
    "cut_gaps": "Start again after a longer pause",
    "keep_ended": "Learn from series that ended",
    "skip_closed": "Leave out closed days",
    "min_history": "Periods a series needs to be tested",
    "metric": "Error that ranks the models",
    "season": "Periods after which a pattern repeats",
    "preset": "Set of models to try",
    "models": "Models added or left out",
    "weights": "Shares of the models",
    "windows": "Past dates to test on",
    "calibration_windows": "Past dates that set the range",
    "level": "Share of real values the range should hold",
    "lowest": "Lowest possible forecast",
    "time_limit": "Time limit in seconds",
    "trust": "Checks of the result",
}
_YOURS = "you "


def _written(value: object) -> str:
    """Writes a setting for a reader who doesn't know Python."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, dict):
        return ", ".join(f"{name}: {item}" for name, item in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    return "none" if value is None else str(value)


def table(result) -> pd.DataFrame:
    """Returns decision, choice, by and reason, one row per decision.

    Settings that this table has no use for are left out.

    Args:
        result: Finished automatic forecast.
    """
    rows = []
    for name, value, reason in result.choices.itertuples(index=False):
        if value in ([], {}, ()):
            continue
        by = "you" if reason.startswith(_YOURS) else "Falak ML"
        title = _TITLES.get(name, name.replace("_", " ").capitalize())
        rows.append((title, _written(value), by, reason))
    dates = result.settings.windows
    mix = _auto_report.mix(result).partition(": ")[2]
    reason = f"together they had the lowest error on {dates} past dates"
    if not dates:
        reason = "the history is too short to compare models"
    rows.append(("Models used", mix, "Falak ML", reason))
    return pd.DataFrame(rows, columns=["decision", "choice", "by", "reason"])
