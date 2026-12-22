# SPDX-License-Identifier: SUL-1.0
"""Aligns complete forecast panels before fitting or applying blend weights."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import ranking
from falak_ml.forecast import scoring
from falak_ml.forecast.compare import check_grid

_AXES = ["origin", "horizon", "unique_id", "model"]
_COLUMNS = [*_AXES, "ds", "reference", "prediction"]
TRUTH = ["actual", "available_at"]


@dataclasses.dataclass(frozen=True, eq=False)
class Panel:
    """One row per target and origin and one prediction column per model."""

    rows: pd.DataFrame
    points: np.ndarray
    names: tuple[str, ...]
    history: pd.DataFrame


def labels(names: abc.Sequence[str], argument: str) -> tuple[str, ...]:
    """Validates grouping dimensions or an ordered list of candidates."""
    if (
        isinstance(names, str)
        or not isinstance(names, abc.Sequence)
        or not all(isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"{argument} must be a sequence of distinct names")
    return tuple(names)


def _part(
    frame: pd.DataFrame, names: tuple[str, ...] | None, *, history: bool
) -> pd.DataFrame:
    """Checks each input before concatenation can coerce numeric dtypes."""
    columns = [*_COLUMNS, *TRUTH] if history else _COLUMNS
    if (
        not isinstance(frame, pd.DataFrame)
        or not frame.columns.is_unique
        or not set(columns).issubset(frame)
    ):
        raise ValueError("Expected forecast rows from run or predict")
    keep = (
        ~frame["model"].isin(["ensemble", "auto", "vote"])
        if names is None
        else frame["model"].isin(names)
    )
    subset = frame.loc[keep].reset_index(drop=True)
    scoring.check_times(subset, history=history)
    ranking.check_training_time(subset)
    numeric = ["reference", "prediction"]
    if history:
        numeric.append("actual")
    for name in numeric:
        subset[name] = _arrays.numeric(
            subset[name].to_numpy(), (len(subset),), name
        )
    return subset[columns]


def align(
    future: tuple[pd.DataFrame, ...],
    names: tuple[str, ...] | None,
    past: tuple[pd.DataFrame, ...] = (),
    *,
    ragged: bool = False,
) -> Panel:
    """Pairs forecasts by their keys and verifies a common information set.

    With ragged, a series can miss past dates that every model misses.
    """
    seen = set()
    live = []
    observed = []
    for index, frame in enumerate(future):
        predictions = _part(frame, names, history=False)
        models = set(predictions["model"])
        if seen.intersection(models):
            raise ValueError("Use distinct candidate names across runs")
        seen.update(models)
        if past:
            history = _part(past[index], names, history=True)
            if models != set(history["model"]):
                raise ValueError(
                    "Candidate names differ in backtest and future"
                )
            if models:
                observed.append(history)
        if models:
            live.append(predictions)
    if names is None:
        names = tuple(sorted(seen))
    if len(names) < 2 or set(names) != seen or "blend" in names:
        raise ValueError(
            "Choose at least two existing candidates, excluding 'blend'"
        )
    upcoming = pd.concat(live, ignore_index=True)
    if upcoming["origin"].nunique() != 1:
        raise ValueError("Expected a single shared future origin")
    if past:
        history = pd.concat(observed, ignore_index=True)
        if history["ds"].max() >= upcoming["origin"].iat[0]:
            raise ValueError("Backtest targets must precede the future origin")
        frame = pd.concat([history[_COLUMNS], upcoming], ignore_index=True)
        for name, marker in zip(TRUTH, [np.nan, "NaT"]):
            column = history[name].to_numpy()
            blanks = np.full(len(upcoming), marker, dtype=column.dtype)
            frame[name] = np.concatenate([column, blanks])
    else:
        history = pd.DataFrame()
        frame = upcoming
    ordered = frame.sort_values(_AXES, ignore_index=True)
    check_grid(
        ordered if past else ordered.assign(actual=np.nan), ragged=ragged
    )
    key = ["origin", "unique_id"]
    if ordered[[*key, "reference"]].drop_duplicates().duplicated(key).any():
        raise ValueError("Inconsistent reference for an origin and series")
    # Preserve explicit tie order after the canonical grid sort.
    columns = pd.Index(ordered["model"].iloc[: len(names)]).get_indexer(names)
    matrix = ordered["prediction"].to_numpy().reshape(-1, len(names))
    rows = ordered.iloc[:: len(names)].reset_index(drop=True)
    return Panel(rows, matrix[:, columns], names, history)


def groups(rows: pd.DataFrame, by: tuple[str, ...]) -> dict:
    """Returns positions in forecast order, including the single global case."""
    if not by:
        return {(): np.arange(len(rows))}
    keys = by[0] if len(by) == 1 else list(by)
    grouping = rows.groupby(keys, sort=False, observed=True).indices
    return {
        key if isinstance(key, tuple) else (key,): indices
        for key, indices in grouping.items()
    }


def updates(
    rows: pd.DataFrame, by: tuple[str, ...]
) -> abc.Iterator[tuple[tuple, np.datetime64, np.ndarray, np.ndarray, bool]]:
    """Yields forecast and released positions, flagging each required refit."""
    origins = rows["origin"].to_numpy()
    releases = rows["available_at"].to_numpy()
    for key, positions in groups(rows, by).items():
        observed = positions[~np.isnat(releases[positions])]
        ordered = observed[np.argsort(releases[observed], kind="stable")]
        dates, starts = np.unique(origins[positions], return_index=True)
        blocks = np.split(positions, starts[1:])
        # A label published exactly at the decision time is still unavailable.
        stops = np.searchsorted(releases[ordered], dates, side="left")
        previous = None
        for date, block, stop in zip(dates, blocks, stops):
            yield key, date, block, ordered[:stop], stop != previous
            previous = stop
