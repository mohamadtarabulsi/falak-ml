# SPDX-License-Identifier: SUL-1.0
"""Tell rows that are not there yet from periods without a sale."""

import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _opening_times as opening
from falak_ml.forecast import _plain_words as plain

# Longest delay of a report in weeks, months or longer periods.
_SHORTEST = 2
# A series without a row for its last periods is late if chance explains that
# in fewer cases than this.
_CHANCE = 0.05
# Whole periods that show how many days one usually has.
_KNOWN = 4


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


def _left(dates: pd.Series, labels: pd.Series, freq: str) -> pd.Series:
    """Counts the days from each date to the end of its period."""
    if calendar.ends(freq):
        return (labels - dates).dt.days
    offset = _frequencies.rule(freq)
    stops = labels.map({day: day + offset for day in labels.unique()})
    return (stops - dates).dt.days - 1


def cut_off(raw: pd.DataFrame, labels: pd.Series, freq: str) -> pd.Series:
    """Finds the series whose last period lacks its last days.

    A total of three days would look like a bad week. Such a series ends a
    few days before the others, has more days to go than in any period
    before, and nearly always has a row on the open days among them.

    Args:
        raw: Rows with unique_id, ds and y that are to be combined.
        labels: Period of each row.
        freq: Calendar of the periods, longer than a day.

    Returns:
        The last period of each of these series.
    """
    days = raw.assign(ds=raw["ds"].dt.normalize(), label=labels)
    days = days[days["y"].notna()].drop_duplicates(["unique_id", "ds"])
    ends_at = days.groupby(["unique_id", "label"], as_index=False)["ds"].max()
    ends_at["left"] = _left(ends_at["ds"], ends_at["label"], freq)
    periods = ends_at.groupby("unique_id")
    last = periods.tail(1).set_index("unique_id")
    most = ends_at.drop(periods.tail(1).index).groupby("unique_id")["left"]
    before = most.agg(["max", "size"]).reindex(last.index)
    dates = pd.Index(sorted(days["label"].unique()))
    behind = len(dates) - 1 - dates.get_indexer(last["label"])
    last = last[
        (last["ds"] < days["ds"].max())
        & (last["left"] > before["max"])
        & (before["size"] >= _KNOWN)
        & (behind <= _SHORTEST)
    ]
    if last.empty:
        return last["label"]
    rows = days[days["unique_id"].isin(last.index)]
    recent = rows["unique_id"].map(last["ds"]) - opening.RECENT
    rows = rows[rows["ds"] > recent]
    shut = opening.closed(rows, "D")
    empty = _sparse(rows, shut, "D")
    late = []
    for name, row in last.iterrows():
        stop = row["ds"] + row["left"] * opening.DAY
        gap = pd.Series({name: row["left"]})
        count = opening.missed(shut, stop, "D", gap)[name]
        late.append(empty[name] ** count < _CHANCE)
    return last["label"][late]


def note(late: pd.Series) -> list[str]:
    """Explains why some periods without a row are not zero."""
    if late.empty:
        return []
    names = plain.listed([*late.index])
    return [
        f"The last rows of {names} are not there yet, so these periods count "
        "as missing and not as zero. Add rows with 0 if nothing was sold"
    ]
