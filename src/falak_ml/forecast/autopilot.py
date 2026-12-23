# SPDX-License-Identifier: SUL-1.0
"""Go from a raw table to a tested forecast in one call."""

from collections import abc
import dataclasses
import os
import pathlib
from typing import Any

import pandas as pd

from falak_ml.forecast import _auto_decisions
from falak_ml.forecast import _auto_engine as engine
from falak_ml.forecast import _auto_horizon
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _auto_report
from falak_ml.forecast import _auto_table
from falak_ml.forecast import _auto_trials
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _pretrained_presets
from falak_ml.forecast import _progress
from falak_ml.forecast import trust
from falak_ml.forecast.cleaning import CleanData
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor
from falak_ml.forecast.settings import check, plain, read, Settings

# Settings that depend on the horizon and the length of the history.
_TESTS = ("windows", "calibration_windows", "min_history")


@dataclasses.dataclass(frozen=True, eq=False)
class AutoResult:
    """A forecast with everything that led to it.

    Print it to read the result in plain words.

    Attributes:
        forecast: One row per series and date with forecast, low and high,
            under the column names of the source. Weekdays and hours at
            which a series is closed have no row.
        settings: Every setting. Save, edit and pass them to advanced.
        choices: The same settings as a table, with the reason for each.
        clean: The repaired rows, and a list of every change.
        trust: Checks for leaks, luck and bad ranges, if they ran.
        predictor: The trained models, ready to save or update.
        notes: Rows, dates and columns that were left out.
        prepared: The rows used for training, the known inputs of the dates to
            forecast and the column names of the source.
    """

    forecast: pd.DataFrame
    settings: Settings
    choices: pd.DataFrame
    clean: CleanData
    trust: trust.TrustReport | None
    predictor: Predictor
    notes: tuple[str, ...]
    prepared: engine.Prepared = dataclasses.field(repr=False)

    def __str__(self) -> str:
        return _auto_report.write(self)

    def save(self, folder: str | os.PathLike[str]) -> pathlib.Path:
        """Writes the forecast, report, settings, changes and models.

        Args:
            folder: New folder.

        Returns:
            The folder, which holds forecast.csv, report.txt, settings.json,
            changes.csv, decisions.csv and model.falak.
        """
        folder = pathlib.Path(folder)
        folder.mkdir(parents=True)
        # Mode x refuses files and links that another program put there.
        for name, table in (
            ("forecast.csv", self.forecast),
            ("changes.csv", self.clean.changes),
            ("decisions.csv", _auto_decisions.table(self)),
        ):
            table.to_csv(folder / name, index=False, mode="x")
        self.settings.save(folder / "settings.json")
        report = _auto_report.write(self, _auto_report.saved(self, ""))
        report = "\n\n".join([report, *map(str, filter(None, [self.trust]))])
        with (folder / "report.txt").open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
        self.predictor.save(folder / "model.falak")
        return folder


def _finish(
    prepared: engine.Prepared,
    settings: Settings,
    choices: pd.DataFrame,
    notes: abc.Iterable[str],
) -> AutoResult:
    """Trains, forecasts and checks."""
    fitted = engine.train(prepared, engine.counted(settings, prepared))
    rows = engine.forecast(fitted, prepared, settings)
    if settings.trust != "none":
        _progress.say("Checking the result")
    return AutoResult(
        rows,
        settings,
        choices,
        prepared.clean,
        engine.check(fitted, settings),
        fitted,
        (*prepared.notes, *notes),
        prepared,
    )


def _unused(reasons: abc.Mapping[str, str]) -> list[str]:
    """Writes one line per reason, with the source name of each column."""
    groups = {}
    for name, why in reasons.items():
        # A text column has one input per word, such as color=red.
        groups.setdefault(why, {})[name.split("=")[0]] = None
    return [", ".join(names) + f": {why}" for why, names in groups.items()]


def auto(
    data: DataSource,
    horizon: int | str,
    *,
    target: str | list[str] | None = None,
    date: str | list[str] | None = None,
    series: str | list[str] | None = None,
    quality: str = "balanced",
    pretrained: bool | None = None,
    change: abc.Mapping[str, Any] | None = None,
    progress: bool | abc.Callable[[str], None] = True,
) -> AutoResult:
    """Forecasts a table and makes every choice on its own.

    It finds the columns and the calendar, repairs the rows, tests the models
    on past dates, mixes the best, adds a range and checks the result. An
    input is used only if it does not give the answer away and lowers the
    error on past dates.

    Args:
        data: File or table in any form that read_data accepts, with any
            column names.
        horizon: Number of periods, or a time such as "4 weeks" or "1 month",
            counted from the last date with a value. A table that ends with a
            month gets whole months.
        target: Column to forecast. Pass several to forecast each of them.
            By default the only column of numbers, or one with a clear name.
            Pass "rows" to count the rows of each period, such as visits.
        date: Column with dates, or the year, month and day columns.
        series: Columns that name a series, such as store and product. Pass
            an empty list to treat all rows as one series.
        quality: "fast", "balanced" or "best".
        pretrained: Whether to use a downloaded model. By default it is used
            if the chronos extra is installed.
        change: Settings to use in place of the automatic choice, such as
            {"combine": "mean", "level": 0.9}, or {"freq": "weekly"} for one
            value per week.
        progress: Whether to tell on stderr what is running, or a function
            that takes each message.

    Returns:
        The forecast, a report, and all settings to repeat or edit the run.

    Raises:
        ValueError: If the target is unclear, the history is too short or a
            setting cannot hold its value.
    """
    if quality not in _auto_plan.PRESETS:
        choices = tuple(_auto_plan.PRESETS)
        raise ValueError(f"quality accepts {choices}, not {quality!r}")
    change = plain(change or {})
    unknown = change.keys() - Settings.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(
            f"Unknown settings {sorted(unknown)}. Choose from "
            f"{list(Settings.__dataclass_fields__)}"
        )
    horizon = change.pop("horizon", horizon)
    check(change)
    if pretrained is None:
        pretrained = _pretrained_presets.available()
    given = {"target": target, "date": date, "series": series}
    given = {name: value for name, value in given.items() if value is not None}
    plan = _auto_plan.Plan(fixed={**given, **change})
    with _progress.shown(progress):
        return _choose(plan, data, horizon, quality, pretrained)


def _choose(
    plan: _auto_plan.Plan,
    data: DataSource,
    horizon: int | str,
    quality: str,
    pretrained: bool,
) -> AutoResult:
    """Fills in the plan step by step, then trains with it."""
    _progress.say("Reading the table")
    source = _auto_table.load(data)
    clean, skipped = _auto_plan.rows(plan, source)
    last = clean.data.loc[clean.data["y"].notna(), "ds"].max()
    plan.put(
        "horizon",
        _auto_horizon.lasting(horizon, clean.freq, last),
        f"you asked for {horizon}",
    )
    history = _auto_plan.history(plan, clean.data, pretrained)
    _auto_plan.tests(plan, history, clean.data)
    skipped = _auto_plan.inputs(plan, clean.data, history, skipped)
    slower = _auto_plan.models(plan, history, quality, pretrained)
    settings = plan.settings()
    prepared, wanted = engine.prepare(source, settings), settings.horizon
    settings = engine.counted(settings, prepared)
    if settings.known or settings.past:
        _progress.say("Finding out which of the other columns help")
    leaks = _auto_trials.leaks(prepared, settings)
    settings = _auto_trials.without(settings, leaks)
    with _progress.shown(False):
        settings, dropped = _auto_trials.helpful(prepared, settings)
    settings = dataclasses.replace(settings, horizon=wanted)
    prepared = engine.prepare(source, settings)
    notes = _unused({**skipped, **leaks, **dropped, **slower})
    return _finish(prepared, settings, plan.table(settings), notes)


def _check_calendar(old: Settings, new: Settings, change) -> None:
    """Refuses a calendar that the other settings were not made for."""
    others = {"horizon", "season", "combine"}
    if old.freq == new.freq or others <= change.keys():
        return
    if _frequencies.rule(old.freq) != _frequencies.rule(new.freq):
        raise ValueError(
            f"These settings are for the calendar {old.freq}. For {new.freq}, "
            "start again with an automatic forecast, or change horizon, season "
            "and combine as well"
        )


def _tested(
    source: pd.DataFrame, settings: Settings, change: abc.Mapping[str, Any]
) -> Settings:
    """Chooses the past dates to test on that suit another horizon."""
    fixed = {name: change[name] for name in _TESTS if name in change}
    plan = _auto_plan.Plan(dataclasses.asdict(settings), fixed=fixed)
    settings = dataclasses.replace(settings, min_history=0)
    _auto_plan.tests(plan, engine.prepare(source, settings).history)
    return plan.settings()


def advanced(
    data: DataSource,
    settings: Settings | abc.Mapping[str, Any] | str | os.PathLike[str],
    *,
    progress: bool | abc.Callable[[str], None] = True,
    **change: Any,
) -> AutoResult:
    """Forecasts a table with settings that are all yours.

    Nothing is chosen for you. Leaks and other problems still show up as
    warnings and in the trust report. Another horizon for saved settings also
    changes the past dates to test on, unless you pass those, too.

    Args:
        data: File or table in any form that read_data accepts.
        settings: Settings, a mapping, or a file written by Settings.save.
        progress: Whether to tell on stderr what is running, or a function
            that takes each message.
        **change: Settings that replace those in the first argument. The
            horizon can be a time such as "4 weeks".

    Returns:
        The same kind of result as auto.

    Raises:
        ValueError: If a setting is missing. The message explains each one.
    """
    reason, start = "you chose it", settings
    if isinstance(settings, (str, os.PathLike)):
        start, reason = Settings.load(settings), "from the saved settings"
    elif not isinstance(settings, Settings):
        start = read({**settings, **change})
    settings = read({**dataclasses.asdict(start), **change})
    _check_calendar(start, settings, change)
    reasons = dict.fromkeys(dataclasses.asdict(settings), reason)
    with _progress.shown(progress):
        _progress.say("Reading the table")
        source = _auto_table.load(data)
        if settings.horizon != start.horizon:
            settings = _tested(source, settings, change)
            again = "chosen again for the new horizon"
            reasons |= dict.fromkeys(_TESTS, again)
        reasons |= dict.fromkeys(change, "you chose it")
        choices = pd.DataFrame(
            [
                (name, value, reasons[name])
                for name, value in dataclasses.asdict(settings).items()
            ],
            columns=["setting", "value", "reason"],
        )
        prepared = engine.prepare(source, settings)
        return _finish(prepared, settings, choices, ())
