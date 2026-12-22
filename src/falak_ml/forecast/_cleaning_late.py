# SPDX-License-Identifier: SUL-1.0
"""Tell rows that are not there yet from periods without a sale."""

import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _opening_times as opening
from falak_ml.forecast import _plain_words as plain

# Longest delay of a report in weeks, months or longer periods.
_SHORTEST = 2
# A series without a row for its last periods is late if chance explains that
# in fewer cases than this.
_CHANCE = 0.05


def _sparse(rows: pd.DataFrame, shut: pd.DataFrame, freq) -> pd.Series:
    """Returns the share of open periods without a row, for each series."""
    seen, every = opening.tally(rows, freq)
    seen, every = (part.mask(shut, 0).sum(axis=1) for part in (seen, every))
    return (every - seen + 1) / (every + 2)


def ends(rows: pd.DataFrame, freq: str | int) -> pd.Series:
    """Finds the series whose last rows are still to come.

    Such a series has a row for nearly every period in which it is open, and
    ends at most a week, a day of hours or two longer periods before the last
    row of all. One that rarely sells, or ended earlier, sold nothing.

    Args:
        rows: One row per series and period with any sale.
        freq: Calendar of the rows.

    Returns:
        The last date of each of these series.
    """
    last = rows.groupby("unique_id")["ds"].max()
    place = calendar.places(rows["ds"], freq).groupby(rows["unique_id"]).max()
    behind = place.max() - place
    if opening.times(freq) > 1:
        start = rows["unique_id"].map(last) - opening.RECENT
        rows = rows[rows["ds"] > start]
    shut = opening.closed(rows, freq)
    behind = behind[behind <= max(_SHORTEST, calendar.short_cycle(freq))]
    count = opening.missed(shut, last.max(), freq, behind)
    chance = _sparse(rows, shut, freq).loc[behind.index] ** count
    return last.loc[behind.index][chance < _CHANCE]


def note(late: pd.Series) -> list[str]:
    """Explains why some periods without a row are not zero."""
    if late.empty:
        return []
    names = plain.listed([*late.index])
    return [
        f"The last rows of {names} are not there yet, so these periods count "
        "as missing and not as zero. Add rows with 0 if nothing was sold"
    ]
