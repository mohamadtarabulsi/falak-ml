# SPDX-License-Identifier: SUL-1.0
"""Ranges for series that end on different dates."""

from collections import abc
import dataclasses
import warnings

import pandas as pd

from falak_ml.forecast import _saved
from falak_ml.forecast import _untested_quantiles as untested
from falak_ml.forecast.auto_quantiles import AutoQuantiles
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _series_ids, _timestamps


def _complete(rows, dates, columns):
    """Returns the series with every input on all dates."""
    ahead = rows.loc[rows["ds"].isin(dates)].dropna(subset=columns)
    counts = ahead.groupby("unique_id")["ds"].nunique()
    return counts.index[counts == len(dates)]


def _released(rows, column, limit):
    """Returns the series whose times in a column all lie before a limit."""
    if column not in rows:
        return rows["unique_id"].unique()
    latest = _timestamps(rows[column]).groupby(rows["unique_id"]).max()
    return latest.index[latest < limit]


def _helpers(rows, end, dates, targets, config):
    """Finds longer series that were known in full at an earlier date."""
    past = rows.loc[rows["ds"] <= end]
    sizes = past.groupby("unique_id").size()
    ready = sizes.index[sizes >= sizes[targets].min()]
    ready = ready.intersection(_released(past, "available_at", dates[0]))
    if config.known:
        ahead = rows.loc[rows["ds"].le(dates[-1])]
        ready = ready.intersection(_released(ahead, "known_at", dates[0]))
        ready = ready.intersection(_complete(rows, dates, [*config.known]))
    return ready


def panels(
    data: DataSource, config, *, pool: bool
) -> abc.Iterator[tuple[tuple[str, ...], pd.DataFrame]]:
    """Splits rows by the last date of each series.

    Args:
        data: Observed rows, and future ones without a value for known inputs.
        config: Settings of the predictor.
        pool: Whether series with later values help the ones that end earlier.

    Yields:
        The series that end on one date, and rows in which all series end
        there. Later values are removed.
    """
    rows = read_data(data)
    rows = rows.assign(unique_id=_series_ids(rows), ds=_timestamps(rows["ds"]))
    observed = rows.loc[rows["y"].notna()]
    ends = observed.groupby("unique_id")["ds"].max()
    lost = set(rows["unique_id"]) - set(ends.index)
    if lost:
        names = ", ".join(sorted(lost)[:3])
        raise ValueError(f"No values for {names}")
    hidden = [name for name in ("y", *config.past) if name in rows]
    for end, group in ends.groupby(ends):
        targets = tuple(group.index)
        dates = pd.date_range(
            end, periods=config.horizon + 1, freq=config.freq
        )[1:]
        members = set(targets)
        if pool:
            later = rows.loc[rows["unique_id"].isin(ends.index[ends >= end])]
            members.update(_helpers(later, end, dates, group.index, config))
        part = rows.loc[
            rows["unique_id"].isin(members) & rows["ds"].le(dates[-1])
        ].copy()
        ahead = part["ds"] > end
        part.loc[ahead, hidden] = float("nan")
        if "available_at" in part:
            part.loc[ahead, "available_at"] = pd.NaT
        yield targets, part if config.known else part.loc[~ahead]


def _short(targets, rows, horizon):
    """Finds the series without a row before a forecast of past dates."""
    sizes = rows.loc[rows["y"].notna()].groupby("unique_id").size()
    return [name for name in targets if sizes[name] <= horizon]


def _apart(searches):
    """Collects the series that were too short for a test."""
    return {
        name
        for ids, search in searches.items()
        if isinstance(search, untested.Untested)
        for name in ids
    }


def compare(predictor, targets, rows, models, options) -> abc.Iterator[tuple]:
    """Tests the models on past dates of the series that are long enough.

    Yields:
        Series names and their search. Series with too few rows for one past
        forecast come separately, with a model that was not tested.
    """
    short = []
    if options.get("windows", "auto") == "auto":
        # pylint: disable-next=protected-access
        short = _short(targets, rows, predictor._config.horizon)
    mask = rows["unique_id"].isin(short)
    long = tuple(name for name in targets if name not in short)
    if long:
        yield long, predictor.fit_quantiles(rows[~mask], models, **options)
    if short:
        options = dict(options, windows=untested.SKIP)
        result = predictor.fit_quantiles(rows[mask], models, **options)
        names = ", ".join(map(str, short[:3]))
        warnings.warn(
            f"{names}: too few rows to test a model "
            f"on past dates. {result.model} forecasts them without a test",
            stacklevel=4,
        )
        yield tuple(short), result


@dataclasses.dataclass(frozen=True, eq=False)
class StaggeredQuantiles(_saved.Saved):
    """Ranges of a StaggeredPredictor, one search for each last date.

    Attributes:
        searches: The finished search of each group of series that end on the
            same date. Series that are too short for a test are apart.
    """

    searches: dict[tuple[str, ...], AutoQuantiles | untested.Untested]
    _config: object = dataclasses.field(repr=False)
    _pool: bool = dataclasses.field(repr=False)

    @property
    def leaderboard(self) -> pd.DataFrame:
        """Ranks the models of each search, by the first date it forecasts."""
        parts = [
            search.leaderboard.assign(
                issue_at=search.future["origin"].iat[0], n_targets=len(ids)
            )
            for ids, search in self.searches.items()
        ]
        return pd.concat(parts, ignore_index=True)

    def predict_quantiles(
        self, data: DataSource | None = None, *, model: str | None = None
    ) -> pd.DataFrame:
        """Forecasts the periods after the last value of each series.

        Args:
            data: Newer rows of the same series, for a new forecast from the
                chosen models. Each series may again end on another date.
            model: Model to use instead of the best one of each search.

        Returns:
            One row for each series, date and probability.
        """
        if data is None:
            parts = [
                (ids, search.predict_quantiles(model=model))
                for ids, search in self.searches.items()
            ]
        else:
            parts = list(self._again(data, model))
        return pd.concat(
            [rows.loc[rows["unique_id"].isin(ids)] for ids, rows in parts],
            ignore_index=True,
        )

    def _again(self, data, model):
        """Trains the chosen models on newer rows."""
        known = {name for ids in self.searches for name in ids}
        short = _apart(self.searches)
        for targets, rows in panels(data, self._config, pool=self._pool):
            new = sorted(set(targets) - known)
            if new:
                names = ", ".join(new[:3])
                raise ValueError(
                    f"No search has seen {names}. Call fit_quantiles again"
                )
            mask = rows["unique_id"].isin(short)
            for ids, search in self.searches.items():
                common = set(ids).intersection(targets)
                if common:
                    part = rows[mask if common <= short else ~mask]
                    yield common, search.predict_quantiles(part, model=model)
