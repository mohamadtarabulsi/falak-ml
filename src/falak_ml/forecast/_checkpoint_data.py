# SPDX-License-Identifier: SUL-1.0
"""Reads history for checkpoint training and keeps missing targets visible."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _checkpoint_windows
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _pretrained_gaps
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import panel
from falak_ml.forecast._short_gaps import FILLED
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _calendar, _normalize, _ordered_calendar


@dataclasses.dataclass(frozen=True)
class _Gaps:
    """The settings that place rows on a calendar without a length limit."""

    freq: str
    max_gap: int
    known: tuple[str, ...]
    past: tuple[str, ...] = ()
    sample_weight: str | None = None


def _leave_out(used: pd.Series, reason: str, joint: bool) -> None:
    """Names the series that cannot train, which stop a joint fit."""
    if not used.any():
        raise ValueError(f"Every series has {reason}")
    if joint and not used.all():
        raise ValueError(
            "Training across series needs a target of each one before the "
            f"origin. Remove {_row_errors.names(used.index[~used])}"
        )
    _checkpoint_windows.report_unused(
        list(used.index), np.flatnonzero(used), reason
    )


@dataclasses.dataclass(frozen=True, eq=False)
class _Uneven(panel.Panel):
    """A panel whose series start on different dates or miss targets.

    Attributes:
        marks: Dates of all targets, with those that only hold the place
            of a gap marked.
        joint: Whether every window needs all series.
    """

    marks: pd.DataFrame = dataclasses.field(repr=False)
    joint: bool = False

    def window(
        self, origin, horizon, *, max_history=None, include_releases=False
    ):
        # The parent class reports any other type.
        known = isinstance(origin, pd.Timestamp)
        plan = self._with_history(origin) if known else self
        history, future = panel.Panel.window(
            plan,
            origin,
            horizon,
            max_history=max_history,
            include_releases=include_releases,
        )
        dates = history["ds"]
        inside = plan.marks["ds"].between(dates.min(), dates.max())
        _short_gaps.mark(history, plan.marks[inside])
        return history, future

    def _with_history(self, origin: pd.Timestamp) -> "_Uneven":
        """Leaves out series that have no published target at the origin.

        The first late publication of any series ends the history of all.
        """
        origin = origin if origin.tz is None else origin.tz_convert(None)
        late = self._rows[self._rows["available_at"] >= origin]
        starts = self._rows.groupby("unique_id")["ds"].min()
        stops = late.groupby("unique_id")["ds"].min().reindex(starts.index)
        stops = stops.fillna(origin)
        used = starts < stops
        used &= starts < stops[used].min()
        date = _row_errors.date(origin)
        _leave_out(used, f"no target published before {date}", self.joint)
        ids = used.index[used]
        return dataclasses.replace(
            self,
            _rows=self._rows[self._rows["unique_id"].isin(ids)],
            _common_start=starts[used].max(),
            marks=self.marks[self.marks["unique_id"].isin(ids)],
        )


def _sparse(seen: pd.DataFrame, freq: str) -> ValueError:
    """Names the longest gap between the targets and the series around it."""
    dates = seen["ds"].drop_duplicates().sort_values()
    after = int(dates.diff().argmax())
    ends = []
    for day in dates.iloc[after - 1 : after + 1]:
        ids = seen.loc[seen["ds"] == day, "unique_id"]
        ends.append(f"{_row_errors.date(day)} ({_row_errors.names(ids)})")
    return ValueError(
        f"At least half of the periods at freq={freq} have no target. The "
        f"longest gap is from {ends[0]} to {ends[1]}. Correct a wrong date, "
        "or pass the spacing of your dates as freq"
    )


def _check_spacing(seen: pd.DataFrame, freq: str) -> None:
    """Refuses targets that leave most of their calendar empty.

    A mistyped year does so for the panel as a whole, whose calendar would
    not fit in memory. A wrong frequency does so between the first and the
    last target of each series.
    """
    start, end = seen["ds"].min(), seen["ds"].max()
    _calendar(start, 2, freq)
    offset = _frequencies.rule(freq)
    count = seen["ds"].nunique()
    if isinstance(offset, _frequencies.FIXED) and (
        end.value - start.value >= 2 * count * offset.nanos
    ):
        raise _sparse(seen, freq)
    dates = pd.date_range(start, end, freq=offset).as_unit("ns")
    if len(dates) >= 2 * count:
        raise _sparse(seen, freq)
    places = pd.Series(dates.searchsorted(seen["ds"]), index=seen.index)
    groups = places.groupby(seen["unique_id"])
    spans = groups.max() - groups.min() + 1
    if spans.sum() >= 2 * len(seen):
        worst = (groups.size() / spans).idxmin()
        raise _sparse(seen[seen["unique_id"] == worst], freq)


def prepare(
    data: DataSource,
    *,
    freq: str,
    known: abc.Sequence[str],
    joint: bool = False,
) -> panel.Panel:
    """Accepts gaps and different first and last dates, unlike panel.prepare.

    A period without a target can be a blank y or an absent row. Training
    never counts it as an observation, so it needs no fill policy. Series
    without a target before the origin are left out, some here and others
    when the window is cut at an origin.
    """
    known = tuple(known)
    source = read_data(data).reset_index(drop=True)
    frame = _normalize(source, known)
    seen = frame["y"].notna()
    used = seen.groupby(frame["unique_id"]).any()
    _leave_out(used, "no target", joint)
    past = frame["ds"] <= frame.loc[seen, "ds"].max()
    kept = frame["unique_id"].isin(used.index[used])
    if not known:  # A later row without features or a target says nothing.
        kept &= past
    source, frame, seen, past = (x[kept] for x in (source, frame, seen, past))
    options = dict(freq=freq, known=known, allow_unequal_starts=True)
    if seen[past].all() and _ordered_calendar(frame, freq) is not None:
        return panel.prepare(source, **options)
    _check_spacing(frame[seen], freq)
    # The check leaves no room for a gap of more than twice the rows.
    limits = _Gaps(freq, 2 * len(source), known)
    rows = _short_gaps.complete(source[past], limits)
    missing = rows.pop(FILLED).to_numpy()
    # Pandas warns about joining an empty table, or blanks of another type.
    if not past.all():
        rows = pd.concat([rows, source[~past].assign(y=np.nan)])
    plan = panel.prepare(rows, **options)
    marks = plan.frame[["unique_id", "ds"]].assign(**{FILLED: missing})
    fields = {f.name: getattr(plan, f.name) for f in dataclasses.fields(plan)}
    return _Uneven(**fields, marks=marks, joint=joint)


def align(
    history: pd.DataFrame, future: pd.DataFrame, freq: str
) -> _regression_features.Panel:
    """Returns the window with NaN for every target that was not observed."""
    window = _regression_features.padded_panel(
        history, future, freq, use_known=len(future.columns) > 2
    )
    filled = _pretrained_gaps.marked(history)
    if filled is None:
        return window
    targets = np.where(filled, np.nan, window.targets)
    return dataclasses.replace(window, targets=targets)
