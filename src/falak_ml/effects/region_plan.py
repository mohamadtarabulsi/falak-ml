# SPDX-License-Identifier: SUL-1.0
"""Plans a test that treats some regions and leaves the others alone.

The idea of rehearsing a regional test on past data comes from GeoLift by
Meta. Falak measures the error on windows that did not choose the regions,
so that the promised chance isn't flattered by the search.
"""

from collections import abc

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.effects import _counterfactuals
from falak_ml.effects import _panels
from falak_ml.effects import _rehearsal
from falak_ml.effects import _wording
from falak_ml.forecast import _saved
from falak_ml.forecast import _validation
from falak_ml.forecast import data as sources

_GOAL = 0.8
_LEVEL = 0.9


def chance(effect: float, error: float, freedom: float) -> float:
    """Returns how often a test finds an effect of the given size.

    An effect counts as found if its 90% range leaves zero out.
    """
    if error <= 0:
        return 1.0
    edge = stats.t.ppf((1 + _LEVEL) / 2, freedom)
    size = abs(effect) / error
    return float(stats.norm.sf(edge - size) + stats.norm.cdf(-edge - size))


def smallest(error: float, freedom: float) -> float:
    """Returns the effect that a test finds four times out of five."""
    edge = stats.t.ppf((1 + _LEVEL) / 2, freedom)
    return float(error * (edge + stats.norm.ppf(_GOAL)))


def _sizes(regions: int | None, count: int, must: int) -> list[int]:
    """Lists how many regions to try treating."""
    if regions is not None:
        regions = _validation.positive(regions, "regions")
        if regions < must or regions > count - 2:
            raise ValueError(
                "Expected regions to cover those in include and to leave at "
                "least two for comparison"
            )
        return [regions]
    sizes = [size for size in (1, 2, 3, 4, 6, 8, 12, 16) if size <= count // 2]
    kept = [size for size in sizes if size >= must]
    if not kept:
        raise ValueError("include names more than half of the regions")
    return kept


class RegionPlan(_saved.Saved):
    """Which regions to treat and what the test can find."""

    def __init__(self, table: pd.DataFrame, row: int, facts: dict):
        """Holds a finished plan. Use plan_region_test to make one."""
        self._table = table
        self._row = row
        self._facts = facts

    @property
    def treat(self) -> list:
        """Regions to treat."""
        return list(self._table["treat"].iat[self._row])

    @property
    def keep(self) -> list:
        """Regions to leave alone and compare with."""
        return [name for name in self._facts["names"] if name not in self.treat]

    @property
    def smallest_effect(self) -> float:
        """Effect, as a share of sales, that is found in 80% of tests."""
        return float(self._table["smallest_effect"].iat[self._row])

    @property
    def chance(self) -> float | None:
        """Chance of finding the effect that was asked for."""
        if self._facts["effect"] is None:
            return None
        return float(self._table["chance"].iat[self._row])

    def table(self) -> pd.DataFrame:
        """Lists the best choice for each number of regions."""
        return self._table.copy()

    def report(self) -> str:
        """Explains the plan in plain sentences."""
        row = self._table.iloc[self._row]
        write, days = _wording.percent, self._facts["days"]
        share, windows, error = row[["share", "windows", "error"]]
        lines = [
            f"Treat {_wording.listed(self.treat, 12)} for {days} days and "
            f"leave the other {len(self.keep)} regions as they are. The "
            f"treated ones make up {write(share)} of the total.",
            f"In {windows} past windows without a test, that comparison was "
            f"off by {write(error)} on average.",
            *_promise(self._facts["effect"], self.chance),
            "The smallest effect that is found in 80% of such tests is "
            f"{write(self.smallest_effect)}.",
            "",
            "Next: start the test, then call event_effect with "
            f"unit={self.treat!r} and the start date.",
            "",
            "Watch out:",
            "- The rehearsal assumes that the test period is as calm as the "
            "past ones.",
            "- Don't change prices or campaigns in the other regions, and "
            "don't stop early because the result looks good.",
            *(f"- {note}" for note in self._facts["notes"]),
        ]
        return "\n".join(lines)


def _promise(effect: float | None, found: float | None) -> list[str]:
    """Says how often an effect of the size asked for would be found."""
    if effect is None:
        return []
    line = (
        f"A true effect of {_wording.percent(effect)} would be found in about "
        f"{min(found, 0.99):.0%} of such tests."
    )
    if found >= _GOAL:
        return [line]
    return [
        line,
        "That is too few to rely on. Run longer, treat more regions or "
        "expect to miss an effect of this size.",
    ]


def _rows(rehearsal, sizes, must, effect) -> pd.DataFrame:
    """Finds and tests the best choice for each number of regions."""
    panel, rows = rehearsal.panel, []
    totals = panel.values.mean(axis=0)
    for size in sizes:
        chosen, errors = _rehearsal.best(rehearsal, size, must)
        error = float(np.sqrt(np.mean(errors**2)))
        # Windows that overlap count as one where they do.
        spans = np.ptp(rehearsal.ends) / rehearsal.length + 1
        freedom = min(len(errors), spans)
        rows.append(
            {
                "regions": size,
                "treat": [panel.names[place] for place in chosen],
                "share": float(
                    totals[chosen].sum() / totals[rehearsal.allowed].sum()
                ),
                "windows": len(errors),
                "error": error,
                "smallest_effect": smallest(error, freedom),
                "chance": (
                    np.nan if effect is None else chance(effect, error, freedom)
                ),
            }
        )
    return pd.DataFrame(rows)


def _periods(dates: pd.Index, days: int) -> int:
    """Turns days into rows of the table."""
    if not isinstance(dates, pd.DatetimeIndex):
        return days
    step = np.median(np.diff(dates.to_numpy())) / np.timedelta64(1, "D")
    return max(1, round(days / float(step)))


def _allowed(panel: _panels.Panel, exclude: abc.Sequence) -> np.ndarray:
    """Returns the positions of the regions that take part."""
    unknown = sorted(map(str, set(exclude).difference(panel.names)))
    if unknown:
        raise ValueError(f"No series is named {unknown[0]!r}")
    allowed = [
        place for place, name in enumerate(panel.names) if name not in exclude
    ]
    if len(allowed) < 4:
        raise ValueError("A test by region needs at least four regions")
    return np.array(allowed)


def plan_region_test(
    panel: sources.DataSource,
    days: int,
    effect: float | None = None,
    *,
    regions: int | None = None,
    include: abc.Sequence = (),
    exclude: abc.Sequence = (),
    relative: bool | None = None,
    season: int | None = None,
) -> RegionPlan:
    """Picks regions to treat so that a real effect would be found.

    The test is rehearsed on past dates, when nothing happened. Regions whose
    past matches the others best are chosen on half of those windows. The
    other half says how large the errors are.

    Args:
        panel: Table or file with a row per region and date. unique_id names the
            region, ds the date and y the value. Columns with other names are
            found, and the report says which ones.
        days: Length of the test.
        effect: Smallest effect worth finding, as a share. 0.05 means that
            sales change by 5%.
        regions: Number of regions to treat. By default the fewest that find
            the effect, or those with the smallest error.
        include: Regions that must be treated.
        exclude: Regions to leave out on both sides.
        relative: Whether to compare regions relative to their size. By
            default this happens when their sizes differ a lot.
        season: Periods in a cycle, such as 7 for days. Detected by default.
    """
    days = _validation.positive(days, "days")
    if effect is not None and not 0 < abs(effect) < 1:
        raise ValueError("Expected effect as a share, such as 0.05 for 5%")
    if set(include) & set(exclude):
        raise ValueError("Name each region in include or in exclude, not both")
    table = _panels.read(panel, list(include))
    table = table.scaled(len(table.dates), relative)
    allowed = _allowed(table, exclude)
    season = season or _counterfactuals.season(table.dates)
    length = _periods(table.dates, days)
    ends = _rehearsal.windows(len(table.dates), length, season)
    rehearsal = _rehearsal.Rehearsal(table, length, ends, season, allowed)
    must = [table.names.index(name) for name in include]
    sizes = _sizes(regions, len(allowed), len(must))
    found = _rows(rehearsal, sizes, must, effect)
    good = np.flatnonzero(found["chance"] >= _GOAL)
    row = int(good[0]) if len(good) else int(found["error"].argmin())
    names = [table.names[place] for place in allowed]
    return RegionPlan(
        found,
        row,
        {
            "names": names,
            "days": days,
            "effect": effect,
            "notes": table.notes,
        },
    )
