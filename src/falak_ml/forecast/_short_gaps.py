# SPDX-License-Identifier: SUL-1.0
"""Carries targets across short gaps and keeps those rows out of scoring."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import _shared
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _calendar, _normalize, _timestamps

FILLED = "_filled"
_KEYS = ["unique_id", "ds"]
_TICK = pd.Timedelta(1, "ns")


def mark(observed: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Tells a recipe which targets are replacements, in row order."""
    if FILLED in rows and rows[FILLED].any():
        observed.attrs["forecast_filled"] = _shared.Shared(rows[FILLED])


def limit(max_gap: int) -> int:
    """Checks a count of periods, where zero requires complete history."""
    if isinstance(max_gap, (int, np.integer)) and max_gap == 0:
        return int(max_gap)
    return _validation.positive(max_gap, "max_gap")


def _released(source: pd.DataFrame, observed: pd.Series) -> pd.Series:
    """Parses release times, which rows without a target may omit."""
    values = source["available_at"]
    given = observed | values.notna() & values.ne("")
    result = pd.Series(pd.NaT, index=source.index, dtype="datetime64[ns]")
    result.loc[given] = _timestamps(values[given])
    return result


def _dates(frame: pd.DataFrame, freq: str, max_gap: int) -> pd.DatetimeIndex:
    """Spans the panel and checks that each row falls on the calendar."""
    start, end = frame["ds"].min(), frame["ds"].max()
    first = frame.loc[frame["ds"] == start, "unique_id"].iloc[0]
    rows = frame.loc[frame["unique_id"] == first, "ds"].sort_values()
    _calendar(start, 2, freq)
    offset = _frequencies.rule(freq)
    # The earliest series covers the whole span, so its row count bounds the
    # calendar before a mistyped date can allocate one.
    most = len(rows) * (max_gap + 1)
    if isinstance(offset, pd.offsets.Tick) and (end - start) >= most * offset:
        raise ValueError(
            f"{first} has too few rows from {start} to {end} for "
            f"max_gap={max_gap} at freq={freq}"
        )
    dates = pd.date_range(start, end, freq=offset).as_unit("ns")
    outside = ~frame["ds"].isin(dates)
    if outside.any():
        key, date = frame.loc[outside, _KEYS].iloc[0]
        rows = frame.loc[frame["unique_id"] == key, "ds"].sort_values()
        raise _calendar_errors.misaligned(key, date, rows, freq)
    return dates


class _Layout:
    """Places source rows on one dense block of dates per series.

    Attributes:
        ids: Series names in sorted order.
        dates: The calendar shared by all blocks.
        codes: Series position of each slot.
        places: Calendar position of each slot.
        rows: Source row in each slot, or -1 where the row is absent.
        donors: Slot of the latest observed target up to each slot.
        missing: Whether a slot has no observed target.
    """

    def __init__(self, frame: pd.DataFrame, freq: str, max_gap: int):
        seen = frame["y"].notna().to_numpy()
        codes, self.ids = pd.factorize(frame["unique_id"], sort=True)
        self.dates = _dates(frame, freq, max_gap)
        places = self.dates.get_indexer(frame["ds"])
        starts = np.full(len(self.ids), len(self.dates))
        np.minimum.at(starts, codes[seen], places[seen])
        if (starts == len(self.dates)).any():
            key = self.ids[int(starts.argmax())]
            raise ValueError(f"{key} has no observed targets")
        sizes = len(self.dates) - starts
        begins = np.cumsum(sizes) - sizes
        self.codes = np.repeat(np.arange(len(sizes)), sizes)
        slots = np.arange(int(sizes.sum()))
        self.places = slots - (begins - starts)[self.codes]
        # Blank rows before the first target carry no information.
        kept = np.flatnonzero(places >= starts[codes])
        target = begins[codes[kept]] + places[kept] - starts[codes[kept]]
        self.rows = np.full(len(slots), -1)
        self.rows[target] = kept
        self.missing = np.ones(len(slots), dtype=bool)
        self.missing[target] = ~seen[kept]
        # Every block opens with a target, so donors stay within a series.
        self.donors = np.maximum.accumulate(np.where(self.missing, 0, slots))
        self._check(slots - self.donors, max_gap)

    def _check(self, age: np.ndarray, max_gap: int) -> None:
        """Rejects the first run of missing targets beyond the limit."""
        if age.max() <= max_gap:
            return
        slot = int((age > max_gap).argmax())
        run = age[self.donors == self.donors[slot]]
        begin = self.donors[slot] + 1
        message = (
            f"{self.ids[self.codes[slot]]} has no targets for {run.max()} "
            f"periods from {self.dates[self.places[begin]]}, more than "
            f"max_gap={max_gap}"
        )
        if self.places[self.donors[slot]] + run.max() == len(self.dates) - 1:
            message += ". Pass keep_ended=True if it stopped for good"
        raise ValueError(message)


def _seasonal(layout: _Layout, targets: np.ndarray, season: int) -> np.ndarray:
    """Points each gap at the season before it, where that was closer so far.

    Before the gap, the value one season earlier has to miss by less than the
    last value did. Otherwise, and if that value is missing too, as on a
    closed weekday, the latest observed target stays.

    Args:
        layout: Slots with the latest observed target up to each one.
        targets: Observed target of each slot, or NaN.
        season: Periods in a season.

    Returns:
        The slot to repeat in each slot.
    """
    groups = pd.Series(targets).groupby(layout.codes)
    now, season_ago = groups.diff().abs(), groups.diff(season).abs()
    better = (now - season_ago).fillna(0).groupby(layout.codes).cumsum() > 0
    slots, donors = np.arange(len(targets)), layout.donors
    seasons = -(-(slots - donors) // season)
    # A series that gains from its season is longer than one.
    earlier = np.maximum(slots - seasons * season, 0)
    chosen = better.to_numpy()[donors] & ~layout.missing[earlier]
    return np.where(chosen, earlier, donors)


def _waits(
    releases: pd.Series, layout: _Layout, places: tuple[np.ndarray, ...], config
) -> pd.Series:
    """Releases a replacement once every row behind it is known.

    Args:
        releases: Release time of each source row.
        layout: Slots of the completed rows.
        places: Source rows behind each slot, the latest value first. It
            decides which value is repeated.
        config: Predictor settings with the calendar.
    """
    stamps = [releases.take(place).reset_index(drop=True) for place in places]
    ends = _calendar(layout.dates[0], len(layout.dates) + 1, config.freq)
    natural = pd.Series(ends[1:][layout.places] - _TICK)
    later = pd.concat([*stamps, natural], axis=1).max(axis=1)
    return stamps[0].where(~layout.missing, later)


def complete(data: DataSource, config) -> pd.DataFrame:
    """Repeats earlier targets over gaps of at most config.max_gap periods.

    Rows marked in the FILLED column count as missing again. Completing a
    stored history or its extension therefore gives the same replacements.

    Args:
        data: History with absent rows or blank targets.
        config: Predictor settings that name each input role.

    Returns:
        Dense rows sorted by ID and date, with a boolean FILLED column. A
        replacement is released no earlier than the end of its own period.
        It takes past inputs from the same donor and a zero training weight.

    Raises:
        ValueError: For duplicate or misaligned dates, longer gaps, and
            absent rows whose known inputs cannot be recovered.
    """
    source = read_data(data).reset_index(drop=True)
    frame = _normalize(source, ())
    # A stored history can end with replacements in every series, if the only
    # series with later targets was too short to train on.
    last = frame.loc[frame["y"].notna(), "ds"].max()
    if FILLED in source:
        frame["y"] = frame["y"].mask(source[FILLED].to_numpy(dtype=bool))
    if frame.duplicated(_KEYS).any():
        raise _calendar_errors.repeated(frame)
    observed = frame["y"].notna()
    if (frame["ds"] > last).any():
        raise ValueError(
            f"No series has a target after {last}. Pass later rows to predict"
        )
    layout = _Layout(frame, config.freq, config.max_gap)
    missing, rows = layout.missing, layout.rows
    latest = rows[layout.donors]
    values = frame["y"].to_numpy()
    targets = np.where(missing, np.nan, values[latest])
    season = _predictor_presets.season(config.freq)
    chosen = rows[_seasonal(layout, targets, season)]
    own = np.where(rows < 0, chosen, rows)
    result = source.take(chosen).reset_index(drop=True)
    result["ds"] = layout.dates[layout.places]
    result["y"] = values[chosen]
    if "available_at" in source:
        result["available_at"] = _waits(
            _released(source, observed), layout, (latest, chosen, own), config
        )
    if config.known:
        absent = rows < 0
        if absent.any():
            slot = int(absent.argmax())
            key = layout.ids[layout.codes[slot]]
            date = layout.dates[layout.places[slot]]
            raise ValueError(
                "Add a row with a blank y and the known inputs for "
                f"{key} at {date}"
            )
        for name in (*config.known, "known_at"):
            result[name] = source[name].to_numpy()[own]
    for name in config.past:
        values = source[name].take(own).reset_index(drop=True)
        result[name] = values.where(values.notna(), result[name])
    if config.sample_weight in source:
        result[config.sample_weight] = result[config.sample_weight].mask(
            missing, 0
        )
    result[FILLED] = missing
    return result


def misplaced(rows: pd.DataFrame, origin: pd.Timestamp) -> ValueError:
    """Says where new rows start instead, and what to do with older ones."""
    name, first = rows.sort_values("ds").iloc[0][["unique_id", "ds"]]
    advice = "Add the rows in between"
    if first < origin:
        advice = "Leave out the rows before, or pass all to predict_panel"
    return ValueError(
        f"Updates must start at {origin}, not {first} (series {name}). "
        f"{advice}"
    )


def append(
    history: pd.DataFrame, data: DataSource, config, origin: pd.Timestamp
) -> pd.DataFrame:
    """Adds raw rows with their release times to a normalized history."""
    source = read_data(data).reset_index(drop=True).copy(deep=False)
    frame = _normalize(source, ())
    if (frame["ds"] < origin).any():
        raise misplaced(frame, origin)
    source[_KEYS] = frame[_KEYS]
    if "available_at" in source:
        source["available_at"] = _released(source, frame["y"].notna())
    else:
        offset = _frequencies.rule(config.freq)
        source["available_at"] = frame["ds"] + offset - _TICK
    if config.known:
        source["known_at"] = _timestamps(source["known_at"])
    source[FILLED] = False
    columns = history.columns.intersection(source.columns, sort=False)
    return pd.concat([history, source[columns]], ignore_index=True)


def extend(
    history: pd.DataFrame, data: DataSource, config, origin: pd.Timestamp
) -> pd.DataFrame:
    """Completes new rows using targets from before the forecast origin."""
    rows = config.normalize(append(history, data, config, origin))
    return rows.loc[rows["ds"] >= origin].reset_index(drop=True)


def scored(rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Drops forecasts whose outcome is a replacement."""
    if FILLED not in history:
        return rows
    keys = history.loc[history[FILLED], _KEYS]
    replaced = pd.MultiIndex.from_frame(rows[_KEYS]).isin(
        pd.MultiIndex.from_frame(keys)
    )
    if replaced.all():
        raise ValueError("No observed targets in the requested windows")
    return rows.loc[~replaced].reset_index(drop=True)


def report(history: pd.DataFrame) -> pd.DataFrame:
    """Lists each replacement with the time it became available."""
    rows = history[_KEYS + ["y", "available_at"]]
    if FILLED not in history:
        return rows.iloc[:0].copy()
    return rows.loc[history[FILLED]].reset_index(drop=True)
