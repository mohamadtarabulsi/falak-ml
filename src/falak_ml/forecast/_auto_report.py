# SPDX-License-Identifier: SUL-1.0
"""Explain an automatic forecast in plain words."""

from collections import abc
import textwrap

import pandas as pd

from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _trust_checks as checks
from falak_ml.forecast._cleaning_work import day
from falak_ml.forecast._column_roles import many

_WIDTH = 79
_SHOWN = 6
# Up to here, a lead over the average of the past is common for pure noise.
_LUCK = 0.1
_KINDS = {
    "naive": "last value again",
    "ridge": "linear",
    "direct_ridge": "linear",
    "extra_trees": "decision trees",
    "hist_boosting": "decision trees",
    "direct_hist_boosting": "decision trees",
    "ets": "level, trend and season",
    "auto_ets": "level, trend and season",
    "theta": "trend and season",
    "dynamic_theta": "trend and season",
    "chronos": "pretrained",
    "croston_sba": "rare sales",
    "tsb": "rare sales",
    "imapa": "rare sales",
}


def _wrap(text: str, first: str = "", later: str = "") -> list[str]:
    """Breaks lines at spaces only, so that paths can be copied."""
    wrapper = textwrap.TextWrapper(
        _WIDTH,
        initial_indent=first,
        subsequent_indent=later,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return wrapper.wrap(text)


def _line(text: str) -> list[str]:
    """Wraps one bullet."""
    return _wrap(text, "- ", "  ")


def _error(rows: pd.DataFrame, column: str, squared: bool = False) -> float:
    """Returns the average error, or one where squares weigh large misses."""
    errors = (rows[column] - rows["actual"]).abs()
    return float((errors**2).mean() ** 0.5 if squared else errors.mean())


def _compared(rows: pd.DataFrame, words: str, squared: bool = False) -> str:
    """Says how much lower the error is than that of a simple guess."""
    simple = _error(rows, "reference", squared) if len(rows) else 0.0
    if not simple:
        return ""
    gain = 1 - _error(rows, "prediction", squared) / simple
    start = " Counting large misses more, that" if squared else " That"
    if abs(gain) < 0.005:
        return f"{start} is the same as {words}."
    side = "less" if gain > 0 else "more"
    return f"{start} is {abs(gain):.0%} {side} than {words}."


def _averaged(rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Replaces the last value by the average of all values up to then."""
    groups = history.groupby("unique_id")["y"]
    usual = groups.cumsum() / (groups.cumcount() + 1)
    known = history[["unique_id"]].assign(
        train_end=history["ds"], reference=usual
    )
    return rows.drop(columns="reference").merge(known)


def _pattern(rows: pd.DataFrame, squared: bool) -> str:
    """Says when the average of the past does about as well as the models."""
    miss = _error(rows, "prediction", squared) if len(rows) else 0.0
    if not miss:
        return ""
    more = _error(rows, "reference", squared) / miss - 1
    if more > _LUCK:
        return ""
    if abs(more) < 0.005:
        size, advice = "as much", "there is hardly a pattern to learn"
    elif more > 0:
        size = f"only {more:.0%} more"
        advice = "there is hardly a pattern to learn"
    else:
        size, advice = f"{-more:.0%} less", "use that instead"
    return f" The average of the past misses by {size}, so {advice}."


def _accuracy(result) -> list[str]:
    """Sums up the forecasts of past dates."""
    # The report reads the same evidence as the trust report.
    # pylint: disable=protected-access
    state = result.predictor._state
    rows = checks.evidence(state)
    if rows.empty:
        return ["The history was too short to test the forecast."]
    error = _error(rows, "prediction")
    usual = rows["actual"].abs().mean()
    dates = rows["origin"].nunique()
    share = f", or {error / usual:.0%} of the usual size" if usual else ""
    place = "1 past date" if dates == 1 else f"{dates} past dates"
    text = (
        f"On {place} the same models missed by {error:,.4g} on average{share}."
    )
    season = result.settings.season
    guess = rows
    words = f"repeating {plain.season_ago(season, result.settings.freq)}"
    if season > 1:
        # pylint: disable-next=protected-access
        guess = checks._season_ago(rows, state.history, season)
    text += _compared(guess, words)
    squared = result.settings.metric.startswith("r")
    if squared:
        # The models were ranked by squares, which suits rare sales.
        text += _compared(guess, words, squared=True)
    return _wrap(text + _pattern(_averaged(rows, state.history), squared))


def _mix(result) -> str:
    """Names the deployed models with their shares."""
    weights = sorted(
        result.predictor.weights.items(), key=lambda pair: -pair[1]
    )
    freq = result.settings.freq
    season = 1 if isinstance(freq, int) else presets.season(freq)
    ago = plain.season_ago(season, freq).removeprefix("the ")
    kinds = {**_KINDS, "seasonal": f"{ago} again"}
    parts = [
        (
            f"{name} ({kinds[name]}) {share:.0%}"
            if name in kinds
            else f"{name} {share:.0%}"
        )
        for name, share in weights
        if share
    ]
    return "Models used: " + ", ".join(parts)


def level(settings) -> str:
    """Writes the share of outcomes that a range should hold."""
    return f"{100 * settings.level:.4g}%"


def _choices(result) -> list[str]:
    """Lists the choices that matter for reading the forecast."""
    chosen = result.settings
    names = {
        "date": "Dates",
        "target": "Forecast column",
        "series": "One forecast for each",
        "combine": "Rows of one period are combined by",
        "stock": "Days that sold out",
        "known": "Inputs known ahead",
        "past": "Inputs known up to today",
        "static": "Fixed facts about a series",
        "categorical": "Fixed labels of a series",
    }
    lines = []
    reasons = dict(zip(result.choices["setting"], result.choices["reason"]))
    for name, title in names.items():
        value = getattr(chosen, name)
        if value:
            if not isinstance(value, str):
                # A text column has one input per word, such as color=red.
                value = ", ".join(dict.fromkeys(v.split("=")[0] for v in value))
            lines.append(f"{title}: {value} ({reasons[name]})")
    if chosen.calibration_windows and chosen.level != _auto_plan.LEVEL:
        reason = reasons["level"]
        text = f"Range: for about {level(chosen)} of the real values"
        lines.append(f"{text} ({reason})")
    lines.append(_mix(result))
    return lines


def named(
    notes: abc.Iterable[str], date: str | list[str], target: str | list[str]
) -> list[str]:
    """Writes cleaning notes with the column names of the source."""
    date, target = ", ".join(many(date)), ", ".join(many(target))
    return [
        note.replace(" in ds ", f" in {date} ").replace(
            "Read y ", f"Read {target} "
        )
        for note in notes
    ]


def _changes(result) -> list[str]:
    """Counts the repairs by reason."""
    counts = result.clean.changes.groupby("reason", sort=False).size()
    lines = [f"Fixed {count:,} x {reason}" for reason, count in counts.items()]
    chosen = result.settings
    return [*named(result.clean.notes, chosen.date, chosen.target), *lines]


def _lean(result) -> list[str]:
    """Says when a range only reaches to one side of the forecast."""
    table = result.forecast.iloc[:, -3:]
    table = table[table["low"] < table["high"]]
    table = table[table["forecast"] != result.settings.lowest]
    # pylint: disable-next=protected-access
    rows = calibration.basis(result.predictor._state)
    for edge, side, where in (("low", 1, "above"), ("high", -1, "below")):
        if (table["forecast"] == table[edge]).any():
            errors = side * (rows["actual"] - rows["prediction"])
            missed = errors[errors > 0]
            if len(missed) > len(errors) / 2:
                return [
                    f"{len(missed):,} of {len(errors):,} past forecasts were "
                    f"too {edge}, by {missed.mean():,.4g} on average, so the "
                    f"real values are more likely {where} the forecast"
                ]
    return []


def _gaps(result) -> list[str]:
    """Names late series and counts the periods without a value."""
    clean, chosen = result.clean, result.settings
    shut = _auto_dates.closed(clean.data, clean.freq)
    late = _auto_dates.late(clean, shut, chosen.max_gap)
    shut = shut if chosen.skip_closed else None
    amount = chosen.empty is None and (
        _auto_plan.combination(many(chosen.target), clean.data)[0] == "sum"
    )
    return [*late, *_auto_dates.absent(clean, shut, amount)]


def _basis(result) -> list[str]:
    """Says when a range is missing or rests on a single past date."""
    # A column of the source can have the name low as well.
    if result.forecast.iloc[:, -2].isna().all():
        return ["The history is too short for a range around the forecast"]
    # pylint: disable-next=protected-access
    rows = calibration.basis(result.predictor._state)
    if rows["origin"].nunique() > 1:
        return []
    return [
        f"The range rests on {len(rows):,} errors from a single past date. "
        "More history makes it safer"
    ]


def _doubts(result) -> list[str]:
    """Collects everything that needs a look."""
    lines = []
    if result.trust is not None:
        bad = result.trust.table
        bad = bad[bad["status"] == checks.FAIL]
        lines += [f"{row.check}? No. {row.finding}" for row in bad.itertuples()]
    lines += [*result.prepared.doubts, *_basis(result)]
    lines += [*_gaps(result), *_lean(result)]
    # A long list of values must not hide the lines on the whole forecast.
    found = result.clean.findings.itertuples()
    return lines + [f"{row.unique_id}: {row.finding}" for row in found]


def _failed(result) -> bool:
    return result.trust is not None and bool(result.trust.failures)


def _next(result) -> str:
    """Suggests the most useful step from here."""
    if _failed(result):
        return "Print result.trust to see what to do about the failed checks."
    return (
        'result.save("folder") keeps the forecast, this report and the '
        "settings. Edit settings.json and pass it to forecast.advanced to "
        "change any choice."
    )


def saved(result, folder: str) -> str:
    """Suggests what to do with the files in a folder."""
    checks_text = (
        f"{folder}report.txt ends with what to do about the failed checks. "
        if _failed(result)
        else ""
    )
    return (
        f"{checks_text}{folder}forecast.csv holds the forecast. To change a "
        f"choice, edit {folder}settings.json and pass it to advanced."
    )


def _series(labels: pd.DataFrame) -> int:
    """Counts the series, which is one if no column names them."""
    return len(labels.drop_duplicates()) if len(labels.columns) else 1


def write(result, step: str | None = None) -> str:
    """Builds the report, which ends with the next step."""
    chosen, table = result.settings, result.forecast
    name = chosen.target if isinstance(chosen.target, str) else "Forecast"
    dates = table[chosen.date if isinstance(chosen.date, str) else "date"]
    # The last columns are the date, the forecast and its range.
    count = _series(table[table.columns[:-4]])
    title = (
        f"{name}, {day(dates.min())} to {day(dates.max())}, "
        f"{count:,} series"
    )
    lines = [title, "=" * len(title), *_accuracy(result)]
    sections = {
        "What was done": [*_choices(result), *_changes(result)],
        "Left out": list(result.notes),
        "Please check": _doubts(result),
    }
    for heading, items in sections.items():
        if items:
            shown = items if heading == "What was done" else items[:_SHOWN]
            lines += ["", heading]
            lines += [line for item in shown for line in _line(item)]
            if len(shown) < len(items):
                lines += _line(f"{len(items) - len(shown):,} more")
    return "\n".join([*lines, "", *_wrap(f"Next: {step or _next(result)}")])
