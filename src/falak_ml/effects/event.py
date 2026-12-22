# SPDX-License-Identifier: SUL-1.0
"""Measures what an event changed at one place or in one series."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.effects import _counterfactuals
from falak_ml.effects import _estimates
from falak_ml.effects import _event_reports
from falak_ml.effects import _event_runs
from falak_ml.effects import _panels
from falak_ml.forecast import _saved
from falak_ml.forecast import data as sources

_PLACES = 60
_DATES = 20


class EventEffect(_saved.Saved):
    """The path after an event next to the path expected without it."""

    def __init__(self, facts, results, pretend, table, used: str):
        """Holds a finished comparison. Use event_effect to make one."""
        self._facts = facts
        self._results = results
        self._pretend = pretend
        self._table = table
        self._used = used

    @property
    def _runs(self) -> pd.DataFrame:
        return self._pretend[self._pretend["model"] == self._used]

    @property
    def effect(self) -> float:
        """Average change per period and place since the event."""
        return self._results[self._used].effect

    @property
    def total(self) -> float:
        """Change added up over all periods and places since the event."""
        return self.effect * self._facts.values

    def effect_range(self, level: float = 0.9) -> tuple[float, float]:
        """Returns the lower and upper end of the likely effect per period."""
        return _event_reports.bounds(
            self._results[self._used],
            self._runs,
            _estimates.check_level(level),
        )

    def table(self) -> pd.DataFrame:
        """Lists actual and expected values since the event."""
        return self._table.copy()

    def weights(self) -> pd.DataFrame:
        """Lists how much each comparison place counts, largest first."""
        return self._facts.weights.copy()

    def pretend_runs(self) -> pd.DataFrame:
        """Lists the events that never happened and what each model found."""
        return self._pretend.drop(columns=["ratio", "score"])

    def leaderboard(self, level: float = 0.9) -> pd.DataFrame:
        """Ranks models by their error on events that never happened.

        error is in units of the usual change from one cycle to the next.
        before_after compares with the average before the event.
        """
        return _event_reports.scores(
            self._pretend,
            self._results,
            self._used,
            _estimates.check_level(level),
        )

    def report(self, level: float = 0.9) -> str:
        """Explains the result in plain sentences."""
        return _event_reports.explain(
            self._facts,
            self._results,
            self._pretend,
            self.leaderboard(level),
            self._used,
            float(self._table["actual"].mean()),
            level,
        )


def _starts(unit, start) -> dict:
    """Returns the start date of each place with the event."""
    if isinstance(unit, abc.Mapping):
        if start is not None or not unit:
            raise ValueError("Give start dates in unit or in start, not both")
        return dict(unit)
    if start is None:
        raise ValueError("Pass start, the first date with the event")
    names = [unit] if isinstance(unit, str) or np.isscalar(unit) else list(unit)
    if not names or len(set(names)) < len(names):
        raise ValueError("Name each place with the event once")
    return {name: start for name in names}


def _waves(panel: _panels.Panel, starts: dict, end) -> list[_event_runs.Wave]:
    """Groups places by the row where their event starts."""
    last = len(panel.dates) if end is None else panel.row(end, after=True)
    rows: dict[int, list[int]] = {}
    for name, date in starts.items():
        rows.setdefault(panel.row(date), []).append(panel.names.index(name))
    if min(rows) < 10:
        raise ValueError(
            f"Found {min(rows)} dates before the event. At least 10 are needed."
        )
    if max(rows) >= last:
        raise ValueError("There are no dates after the start of the event")
    return [
        _event_runs.Wave(tuple(places), row, last)
        for row, places in sorted(rows.items())
    ]


def _compared(panel, starts, others, exclude) -> tuple[int, ...]:
    """Lists the comparison places."""
    named = set(others or ()) | set(exclude)
    unknown = named.difference(panel.names)
    if unknown:
        raise ValueError(f"No series is named {sorted(map(str, unknown))[0]!r}")
    chosen = panel.names if others is None else others
    apart = set(starts) | set(exclude)
    return tuple(
        index
        for index, name in enumerate(panel.names)
        if name in chosen and name not in apart
    )


def _try(panel, waves, others, methods, season):
    """Runs every model on the event and on events that never happened."""
    pretend = _event_runs.elsewhere(waves, others, panel.names, _PLACES)
    pretend += _event_runs.before(waves, others, panel.dates, season, _DATES)
    if not pretend:
        raise ValueError(
            "The history before the event is too short to test on. Measure "
            "fewer dates with end, or add places without the event."
        )
    results, rows, failures = {}, [], {}
    for name, method in methods.items():
        try:
            found = _event_runs.measure(panel, waves, others, method, season)
            runs = [
                _event_runs.measure(
                    panel, item.waves, item.others, method, season
                )
                for item in pretend
            ]
        except (ValueError, np.linalg.LinAlgError) as error:
            failures[name] = str(error)
            continue
        results[name] = found
        for item, run in zip(pretend, runs):
            rows.append(
                {
                    "model": name,
                    "kind": item.kind,
                    "where": item.label,
                    "effect": run.effect,
                    "ratio": run.effect / run.miss,
                    "score": run.effect / run.change,
                }
            )
    if not results:
        raise ValueError(f"No model could be used: {failures}")
    return results, pd.DataFrame(rows), failures


def _table(panel, waves, result) -> pd.DataFrame:
    """Lists every measured value next to the expected one."""
    parts = []
    for wave, line in zip(waves, result.lines):
        rows = slice(wave.start, wave.end)
        places = list(wave.places)
        actual = panel.values[rows][:, places]
        parts.append(
            pd.DataFrame(
                {
                    "places": ", ".join(str(panel.names[i]) for i in places),
                    "ds": panel.dates[rows],
                    "actual": actual.mean(axis=1),
                    "expected": line[rows],
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)
    return table.assign(gap=table["actual"] - table["expected"])


def _weights(panel, others, result) -> pd.DataFrame:
    """Lists the comparison places by their share."""
    if result.weights is None:
        return pd.DataFrame(columns=["unique_id", "weight"])
    table = pd.DataFrame(
        {
            "unique_id": [panel.names[index] for index in others],
            "weight": result.weights,
        }
    )
    return table.sort_values("weight", ascending=False, ignore_index=True)


def event_effect(
    panel: sources.DataSource,
    unit,
    start=None,
    *,
    end=None,
    others: abc.Sequence | None = None,
    exclude: abc.Sequence = (),
    models: abc.Sequence[str] | abc.Mapping | None = None,
    relative: bool | None = None,
    season: int | None = None,
) -> EventEffect:
    """Compares what happened with what would have happened anyway.

    Other places without the event show what would have happened. Without
    any, the series is continued from its own past. Every model is tried on
    places and dates where nothing happened. The one that finds the least
    there gives the answer, and its misses there give the range.

    Args:
        panel: Table or file with a row per place and date. unique_id names the
            place, ds the date and y the value. Columns with other names are
            found, and the report says which ones.
        unit: Place with the event, a list of places, or a mapping of places
            to start dates if the event reached them at different times.
        start: First date with the event.
        end: Last date to measure. By default the last date of the table.
        others: Places to compare with. By default all places without the
            event.
        exclude: Places to leave out, such as neighbors that felt the event.
        models: Names from effects.models(), or a mapping of names to Falak
            forecast models that continue the series from its own past.
        relative: Whether to compare places relative to their average. By
            default this happens when their sizes differ a lot.
        season: Periods in a cycle, such as 7 for days. Detected by default.
    """
    starts = _starts(unit, start)
    table = _panels.read(panel, list(starts))
    waves = _waves(table, starts, end)
    table = table.scaled(waves[0].start, relative)
    compared = _compared(table, starts, others, exclude)
    methods = _counterfactuals.lineup(models, bool(compared))
    season = season or _counterfactuals.season(table.dates)
    results, pretend, failures = _try(table, waves, compared, methods, season)
    errors = pretend.groupby("model")["score"].agg(lambda x: np.mean(x**2))
    used = min(results, key=errors.__getitem__)
    notes = []
    if models is not None:  # Not every default suits every table.
        notes = [
            f"{name} was left out: {why}" for name, why in failures.items()
        ]
    facts = _event_reports.Facts(
        tuple(starts),
        str(table.dates[waves[0].start]),
        sum(wave.size for wave in waves),
        len(compared),
        bool((table.levels != 1).any()),
        _weights(table, compared, results[used]),
        (*table.notes, *notes),
    )
    return EventEffect(
        facts, results, pretend, _table(table, waves, results[used]), used
    )
