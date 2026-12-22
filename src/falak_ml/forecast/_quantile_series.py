# SPDX-License-Identifier: SUL-1.0
"""Reads gaps, ended and short series for a predictor's quantile models.

Quantile recipes need complete series that end together. The predictor's own
rules decide which rows reach them. Ended series join every past window they
reached, and short series receive a baseline with a range.
"""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import _series_split
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast.data import read_data
from falak_ml.forecast.panel import _normalize, _timestamps

_KEYS = ["unique_id", "ds"]


def rules(config):
    """Returns the predictor settings that change which rows a model gets."""
    if config.max_gap or config.min_history or config.keep_ended:
        return config
    return None


@dataclasses.dataclass(frozen=True)
class Source:
    """Rows for one quantile search.

    Attributes:
        frame: Series that end together, with any future known inputs.
        ended: Complete rows of series that stopped early.
        short: Series below min_history, which only receive a baseline.
    """

    frame: pd.DataFrame
    ended: pd.DataFrame | None = None
    short: _short_series.ShortSeries | None = None

    @property
    def history(self) -> pd.DataFrame:
        """Returns the observed rows of the running series."""
        return self.frame.dropna(subset="y", ignore_index=True)

    @property
    def rows(self) -> pd.DataFrame:
        """Returns every row that a past forecast can learn from."""
        if self.ended is None:
            return self.frame
        return pd.concat([self.frame, self.ended], ignore_index=True)

    def folds(
        self, horizon: int, windows: int, step: int | None, warmup: int = 0
    ) -> list:
        """Splits past forecasts into panels whose series end together.

        An ended series joins a window that it reached in full. It needs as
        many earlier rows as the shortest running series has before the first
        validation window, so any model that covers one also covers the other.

        Args:
            horizon: Number of dates in each window.
            windows: Number of validation windows.
            step: Distance between windows. Defaults to the horizon.
            warmup: Earlier windows that only calibrate a point model.

        Returns:
            Pairs of a panel and the number of forecasts to score on it.
        """
        count = warmup + windows
        if self.ended is None:
            return [(self.frame, count)]
        history = self.history
        dates = np.sort(history["ds"].unique())
        stops = len(dates) - np.arange(count)[::-1] * (step or horizon)
        if stops[0] <= horizon:
            raise ValueError("Not enough history for horizon, windows and step")
        least = _sizes(history, dates[stops[warmup] - horizon]).min()
        result = []
        for stop in stops:
            last, origin = dates[stop - 1], dates[stop - horizon]
            ended = self.ended.loc[self.ended["ds"] <= last]
            sizes = _sizes(ended, origin)
            reached = set(ended.loc[ended["ds"] == last, "unique_id"])
            names = reached.intersection(sizes.index[sizes >= least])
            parts = [
                history.loc[history["ds"] <= last],
                ended.loc[ended["unique_id"].isin(names)],
            ]
            result.append((pd.concat(parts, ignore_index=True), 1))
        return result

    def scored(self, forecasts: pd.DataFrame) -> pd.DataFrame:
        """Drops forecasts whose outcome is a replacement."""
        return _short_gaps.scored(forecasts, self.rows)

    def baseline(self, levels: tuple[float, ...]) -> pd.DataFrame | None:
        """Forecasts the short series with a range from the longer ones."""
        if self.short is None or self.short.rows.empty:
            return None
        rows, config = self.short.rows, self.short.config
        points = _short_series.baseline(rows, config)
        period = _predictor_presets.season(config.freq)
        history = self.history
        spreads = {
            size: _spread(history, size, config.horizon, levels)
            for size in (1, period)
        }
        parts = []
        for name, part in points.groupby("unique_id"):
            values = _observed(rows.loc[rows["unique_id"] == name])
            size = period if len(values) >= period else 1
            level = np.nanmean(np.abs(values))
            grid = part["prediction"].to_numpy()[:, None]
            table = grid + level * spreads[size]
            result = part.loc[part.index.repeat(len(levels))].assign(
                quantile=np.tile(levels, len(part)),
                prediction=table.ravel(),
                train_end=rows["ds"].max(),
                n_train=len(values),
                bridge=0,
            )
            parts.append(result)
        return pd.concat(parts, ignore_index=True)


def _sizes(rows: pd.DataFrame, origin) -> pd.Series:
    """Counts the rows of each series before one forecast."""
    return rows.loc[rows["ds"] < origin].groupby("unique_id").size()


def _observed(rows: pd.DataFrame) -> np.ndarray:
    """Returns targets with replacements blanked."""
    values = rows["y"]
    if _short_gaps.FILLED in rows:
        values = values.mask(rows[_short_gaps.FILLED].astype(bool))
    return values.to_numpy(dtype=float)


def _spread(
    history: pd.DataFrame, period: int, horizon: int, levels: tuple
) -> np.ndarray:
    """Measures how far a repeated cycle misses, relative to each level.

    Returns:
        Offsets around the median, with one row per lead.
    """
    misses = [[] for _ in range(horizon)]
    for _, part in history.groupby("unique_id"):
        values = _observed(part)
        level = np.nanmean(np.abs(values))
        if not level:
            continue
        for lead in range(horizon):
            lag = min((lead // period + 1) * period, len(values) - 1)
            misses[lead].append((values[lag:] - values[:-lag]) / level)
    table = np.zeros((horizon, len(levels)))
    for lead, errors in enumerate(misses):
        if errors:
            pool = np.concatenate(errors)
            pool = pool[~np.isnan(pool)]
            table[lead] = np.quantile(pool, levels) - np.median(pool)
    return table


def _later(rows: pd.DataFrame, history: pd.DataFrame, config) -> pd.DataFrame:
    """Selects future known inputs of the series that receive forecasts."""
    keys = _normalize(rows, ())
    keep = keys["unique_id"].isin(history["unique_id"].unique())
    result = rows.loc[keep, [*config.known]].assign(
        unique_id=keys["unique_id"],
        ds=keys["ds"],
        y=np.nan,
        known_at=_timestamps(rows["known_at"]),
    )
    if _short_gaps.FILLED in history:
        result[_short_gaps.FILLED] = False
    return result


def read(data, config=None) -> Source:
    """Applies the predictor's rules, or keeps complete data as it is."""
    if isinstance(data, Source):
        return data
    rows = read_data(data)
    if config is None:
        return Source(rows)
    rows = rows.reset_index(drop=True)
    keys = _normalize(rows, ())
    last = keys["ds"].where(keys["y"].notna()).max()
    later = keys["ds"] > last
    history, _, apart = _series_split.split(config, rows.loc[~later])
    frame = config.normalize(history)
    if config.known and later.any():
        future = _later(rows.loc[later], frame, config)
        frame = pd.concat([frame, future], ignore_index=True)
    return Source(frame, apart.ended, apart.short)


def join(live: pd.DataFrame, extra: pd.DataFrame | None) -> pd.DataFrame:
    """Adds the short series to the forecasts of every model."""
    if extra is None:
        return live.reset_index(drop=True)
    parts = []
    for name, rows in live.groupby("model", sort=False):
        both = pd.concat([rows, extra.assign(model=name)[rows.columns]])
        parts.append(both.sort_values([*_KEYS, "quantile"]))
    return pd.concat(parts, ignore_index=True)
