# SPDX-License-Identifier: SUL-1.0
"""Explain why a newer forecast differs from an older one."""

import dataclasses
import os

import pandas as pd

from falak_ml.forecast import _change_words as words
from falak_ml.forecast import _change_worlds as worlds
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast import _step_labels
from falak_ml.forecast._cleaning_work import day
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _series_ids, _timestamps
from falak_ml.forecast.predictor import Predictor

_KEYS = ["unique_id", "ds"]
_SHOWN = 5


@dataclasses.dataclass(frozen=True, eq=False)
class ForecastChange:
    """The difference between two forecasts, divided among its reasons.

    Print it to read the reasons, the largest first.

    Attributes:
        table: One row per series and date that both forecasts cover, with
            the old and the new forecast, the change and one column per
            reason. The reasons add up to the change.
        reasons: One row per series and reason, summed over the dates and
            ordered by size, with what happened in words.
        notes: What the comparison leaves out.
    """

    table: pd.DataFrame
    reasons: pd.DataFrame
    notes: tuple[str, ...]

    def report(self, series: int = _SHOWN) -> str:
        """Explains the total and the series that changed most.

        Args:
            series: Number of series to list.
        """
        sums = self.table.groupby("unique_id")[["old", "new", "change"]].sum()
        first, last = self.table["ds"].min(), self.table["ds"].max()
        total = self.table[["old", "new", "change", *worlds.REASONS]].sum()
        lines = [
            f"Forecast for {day(first)} to {day(last)}, "
            f"{len(sums):,} series: {words.moved(total)}."
        ]
        if len(sums) > 1:
            parts = total[list(worlds.REASONS)]
            parts = parts[parts != 0].sort_values(key=abs, ascending=False)
            lines += [
                f"  {plain.signed(value):>8}  {words.TITLES[name]}"
                for name, value in parts.items()
            ]
            lines.append("")
        order = sums["change"].abs().sort_values(ascending=False, kind="stable")
        for key in order.index[:series]:
            rows = self.reasons[self.reasons["unique_id"] == key]
            causes = "; ".join(
                f"{row.what} ({plain.signed(row.change)})"
                for row in rows.itertuples()
            )
            text = f"{key}: {words.moved(sums.loc[key])}"
            lines.append(f"{text}. {causes}." if causes else f"{text}.")
        if len(sums) > series:
            lines.append(f"{len(sums) - series:,} more series in table.")
        return "\n".join([*lines, *self.notes])

    def __str__(self):
        return self.report()


def _opened(item) -> Predictor:
    """Returns the predictor behind a file or an automatic result."""
    if isinstance(item, (str, os.PathLike)):
        item = Predictor.load(item)
    item = getattr(item, "predictor", item)
    if not isinstance(item, Predictor):
        raise ValueError(
            "Expected a fitted Predictor or a file written by Predictor.save, "
            f"not {type(item).__name__}"
        )
    return item


def _side(item, future: DataSource | None, name: str) -> worlds.Side:
    """Repeats one forecast and keeps what it was made from."""
    predictor = _opened(item)
    # pylint: disable-next=protected-access
    config, fit = predictor._config, predictor._state
    if config.known and future is None:
        raise ValueError(
            f"Pass {name}_future, the inputs {list(config.known)} that the "
            f"{name} forecast was made with"
        )
    plan = None
    if config.known:
        plan = _step_labels.encoded(config, read_data(future))
        plan = plan.assign(
            unique_id=_series_ids(plan),
            ds=_timestamps(plan["ds"]),
            known_at=_timestamps(plan["known_at"]),
        ).set_index(_KEYS)
        names = [*config.known, "known_at"]
        plan = plan[names].astype({key: float for key in config.known})
    inputs = None if plan is None else plan.reset_index()
    rows = fit.predict(inputs, "ensemble").set_index(_KEYS)
    return worlds.Side(config, fit, plan, rows["prediction"])


def _checked(old: worlds.Side, new: worlds.Side) -> worlds.Worlds:
    """Makes sure that the two forecasts can be compared."""
    if old.config.freq != new.config.freq:
        raise ValueError(
            f"The forecasts use different calendars, {old.config.freq} and "
            f"{new.config.freq}"
        )
    if new.origin < old.origin:
        raise ValueError(
            f"The first forecast starts on {day(old.origin)}, after the "
            f"second on {day(new.origin)}. Pass the older one first"
        )
    pair = worlds.Worlds(old, new)
    if pair.grid.empty:
        last = old.forecast.index.get_level_values("ds").max()
        raise ValueError(
            "The forecasts share no series and date. The older one ends on "
            f"{day(last)} and the newer one starts on {day(new.origin)}"
        )
    return pair


def _notes(pair: worlds.Worlds) -> tuple[str, ...]:
    """Counts the series that only one forecast covers."""
    shared = set(pair.grid.unique(0))
    notes = []
    for side, name in ((pair.old, "older"), (pair.new, "newer")):
        alone = set(side.forecast.index.unique(0)) - shared
        if alone:
            notes.append(
                f"Not compared, only in the {name} forecast or too short to "
                f"train on: {plain.listed(sorted(alone))}."
            )
    return tuple(notes)


def explain_change(
    old: Predictor | str | os.PathLike,
    new: Predictor | str | os.PathLike,
    *,
    old_future: DataSource | None = None,
    new_future: DataSource | None = None,
) -> ForecastChange:
    """Divides the change between two forecasts among its reasons.

    For every series and date that both forecasts cover, the forecast is made
    again with one ingredient replaced at a time: the rows that arrived in
    between, corrected or removed past rows, edited inputs, and the models
    with their settings. The average over every order of replacement gives
    each reason its share, so the shares add up to the change.

    Mixtures that neither predictor was trained on need another fit of the
    models in use. There are at most six, and none if only new rows arrived
    or only inputs were edited.

    Args:
        old: Older predictor, as a fitted object or a saved file.
        new: Newer predictor for the same series.
        old_future: Inputs passed to predict for the older forecast. Needed
            if it knows inputs ahead.
        new_future: The same for the newer forecast.

    Returns:
        The change per series and date with its reasons, and a report.

    Raises:
        ValueError: If the forecasts share no date, use different calendars,
            come in the wrong order or lack their inputs.
    """
    pair = _checked(
        _side(old, old_future, "old"), _side(new, new_future, "new")
    )
    table = pd.DataFrame(
        {
            "old": pair.old.forecast.loc[pair.grid],
            "new": pair.new.forecast.loc[pair.grid],
        }
    )
    table["change"] = table["new"] - table["old"]
    table = table.join(pair.split())
    reasons = words.reasons(pair, table)
    table = _step_labels.decoded(pair.new.config, table.reset_index())
    return ForecastChange(table, reasons, _notes(pair))
