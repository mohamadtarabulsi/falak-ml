# SPDX-License-Identifier: SUL-1.0
"""Finds dates on which a series was far from its usual self."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _plain_words
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import data as sources

_FEWEST = 20
_SHOWN = 10
# Turns the median distance into a standard deviation for bell-shaped errors.
_BELL = 1.4826


@dataclasses.dataclass(frozen=True, eq=False)
class UnusualDates:
    """Values that differ from what the days around them suggest.

    Attributes:
        table: One row per unusual value, the furthest from usual first.
            distance counts how many typical errors it is away.
        checked: Number of values that were judged.
        subject: Name of the column.
    """

    table: pd.DataFrame
    checked: int
    subject: str

    def report(self) -> str:
        """Lists the most unusual values in plain words."""
        count = len(self.table)
        if not count:
            return (
                f"None of the {self.checked:,} values of {self.subject} is far "
                "from the days around it."
            )
        lines = [
            f"{count:,} of {self.checked:,} values of {self.subject} are far "
            "from the days around them.",
        ]
        for row in self.table[:_SHOWN].itertuples():
            when = str(row.ds).removesuffix(" 00:00:00")
            # A table with one series has no name for it.
            name = "" if row.unique_id == "series" else f"{row.unique_id}, "
            lines.append(
                f"- {name}{when}: {row.y:,.4g}, usually about {row.usual:,.4g}"
            )
        if count > _SHOWN:
            lines.append(f"- and {count - _SHOWN:,} more in the table")
        lines.append(
            "A real event, such as a promotion, is unusual too. Look before "
            "you correct anything."
        )
        return "\n".join(lines)


def _usual(values: pd.Series, season: int) -> tuple[np.ndarray, float]:
    """Returns the usual value of each date and the usual error.

    Medians keep the unusual values from hiding themselves.
    """
    width = max(2 * season + 1, 7)
    level = values.rolling(width, center=True, min_periods=season + 1).median()
    level = level.bfill().ffill()
    phase = np.arange(len(values)) % season
    around = level + (values - level).groupby(phase).transform("median")
    error = (values - around).abs()
    spread = _BELL * error.median()
    # Counts such as 0, 0, 1, 0 have a median error of zero.
    floor = np.sqrt(max(values.abs().median(), 1.0)) if _counts(values) else 0
    return around.to_numpy(), max(spread, floor, 1e-9 * (1 + error.max()))


def _counts(values: pd.Series) -> bool:
    given = values.dropna()
    return bool((given.ge(0) & given.mod(1).eq(0)).all())


def unusual_dates(
    data: sources.DataSource,
    *,
    target: str | None = None,
    date: str | None = None,
    series: str | list[str] | None = None,
    distance: float = 4.5,
) -> UnusualDates:
    """Compares each value with the same weekday or month around it.

    Args:
        data: Table or file with one row per date, or per series and date.
        target: Column to check. By default it is found by name.
        date: Column with the dates.
        series: Columns that name a series, such as store and product.
        distance: How many typical errors away a value must be. Ordinary
            noise almost never gets as far as 4.5.

    Returns:
        The unusual values and a report.

    Raises:
        ValueError: No column holds dates, or every series is too short.
    """
    named = {"target": target, "date": date, "series": series}
    fixed = {name: value for name, value in named.items() if value is not None}
    plan = _auto_plan.Plan(fixed=fixed | {"fix": ["duplicates"]})
    clean = _auto_plan.rows(plan, sources.read_data(data))[0]
    freq = clean.freq
    season = 1 if isinstance(freq, int) else _predictor_presets.season(freq)
    found, checked = [], 0
    for _, rows in clean.data.groupby("unique_id", sort=False):
        if rows["y"].notna().sum() < max(_FEWEST, 3 * season):
            continue
        usual, spread = _usual(rows["y"].reset_index(drop=True), season)
        checked += int(rows["y"].notna().sum())
        away = (rows["y"].to_numpy() - usual) / spread
        part = rows[["unique_id", "ds", "y"]].assign(usual=usual, distance=away)
        found.append(part[np.abs(away) > distance])
    if not checked:
        raise ValueError(
            f"Every series is too short. Each needs {max(_FEWEST, 3 * season)} "
            "dates with a value"
        )
    table = pd.concat(found, ignore_index=True)
    order = table["distance"].abs().sort_values(ascending=False).index
    subject = plan.values["target"]
    if not isinstance(subject, str):
        subject = _plain_words.listed(list(subject))
    return UnusualDates(
        table.loc[order].reset_index(drop=True), checked, subject
    )
