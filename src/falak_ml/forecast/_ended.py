# SPDX-License-Identifier: SUL-1.0
"""Trains and scores a predictor on series that stopped before the others.

A panel of survivors looks easier to forecast than the panel that existed at
the time. Ended series therefore join training and every validation window in
which they still had data. They never receive a live forecast.
"""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _origins
from falak_ml.forecast import _predictor_minimum
from falak_ml.forecast import _ragged
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _normalize


def enabled(value: bool) -> bool:
    """Checks the keep_ended option."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("keep_ended must be a boolean")
    return bool(value)


def _targets(source: pd.DataFrame) -> pd.DataFrame:
    """Reads IDs, dates and targets, blanking any replaced values."""
    rows = _normalize(source, ())
    if _short_gaps.FILLED in source:
        replaced = source[_short_gaps.FILLED].to_numpy(dtype=bool)
        rows["y"] = rows["y"].mask(replaced)
    return rows


def _names(parts: list[pd.DataFrame], config) -> pd.Index:
    """Finds series whose last target is over max_gap periods old."""
    rows = pd.concat([_targets(part) for part in parts])
    last = rows.dropna(subset="y").groupby("unique_id")["ds"].max()
    limit = last.max()
    if config.max_gap:
        limit = pd.date_range(
            end=limit,
            periods=config.max_gap + 1,
            freq=_frequencies.rule(config.freq),
        )[0]
    return last.index[last < limit]


def _checked(rows: pd.DataFrame, config) -> pd.DataFrame:
    """Validates each group of series that ended together."""
    keys = _targets(rows)
    seen = keys["ds"].where(keys["y"].notna())
    last = seen.groupby(keys["unique_id"]).transform("max")
    # Blank rows after the final target only hold inputs nobody will use.
    kept = (keys["ds"] <= last).to_numpy()
    rows, last = rows.loc[kept], last[kept]
    if not config.max_gap:
        return config.checked(rows)[0]
    parts = [
        config.checked(part.reset_index(drop=True))[0]
        for _, part in rows.groupby(last.to_numpy())
    ]
    return _short_series.join(*parts)


def split(config, data: DataSource, tuning_data: DataSource | None = None):
    """Separates series that end before the panel's last date.

    Returns:
        Training and tuning rows of the running series, then all checked rows
        of the ended ones, or None without the option or any such series.
    """
    if not config.keep_ended:
        return data, tuning_data, None
    parts = [read_data(data).reset_index(drop=True)]
    if tuning_data is not None:
        parts.append(read_data(tuning_data).reset_index(drop=True))
    names = _names(parts, config)
    if names.empty:
        return data, tuning_data, None
    running, ended = [], []
    for part in parts:
        mask = _targets(part)["unique_id"].isin(names)
        running.append(part.loc[~mask].reset_index(drop=True))
        ended.append(part.loc[mask])
    rows = _checked(pd.concat(ended, ignore_index=True), config)
    held = running[1] if len(running) > 1 else None
    return running[0], held, rows


def restore(config, history: pd.DataFrame, table: dict | None, read):
    """Checks stored ended series against the running ones."""
    if table is None:
        return None
    rows = _checked(read(table), config)
    ends = rows.groupby("unique_id")["ds"].max()
    if (
        not config.keep_ended
        or ends.index.isin(history["unique_id"]).any()
        or ends.max() >= history["ds"].max()
    ):
        raise ValueError("Invalid ended series")
    return rows


def _prefix(ended: pd.DataFrame, history: pd.DataFrame, prefix: pd.DataFrame):
    """Keeps outcomes known before the reserved calibration period."""
    last = prefix["ds"].max()
    if last == history["ds"].max():
        return ended
    start = history.loc[history["ds"] > last, "ds"].min()
    releases = ended.groupby("unique_id")["available_at"].cummax()
    return ended.loc[(ended["ds"] <= last) & (releases < start)]


def _eligible(config, rows: pd.DataFrame, origins, candidates) -> list:
    """Lists past forecasts that every candidate can issue for a series."""
    # Inputs for dates after the end were never recorded.
    least = config.horizon if config.known else 1
    tail = rows.groupby("unique_id").cumcount(ascending=False)
    wanted = rows.loc[(tail >= least) & rows["origin"].isin(origins)]
    pairs = []
    for origin, requests in wanted.groupby("origin"):
        released = rows.loc[
            rows["unique_id"].isin(requests["unique_id"])
            & (rows["released_at"] < origin)
        ]
        counts = requests.set_index("unique_id")["n_train"]
        pairs.extend(
            (name, origin)
            for name, part in released.groupby("unique_id")
            if _predictor_minimum.covers(
                config, candidates, part, counts[name] - len(part)
            )
        )
    return pairs


def schedule(
    config, history, prefix, ended, candidates, windows, step, cutoffs
) -> tuple[pd.DataFrame, _origins.Requests]:
    """Adds ended series to the panel behind a set of past forecasts.

    Args:
        config: Predictor settings.
        history: Complete history of the running series.
        prefix: Their rows before any reserved calibration period.
        ended: Checked rows of the ended series.
        candidates: Recipes that must all cover a series before it is scored,
            or none to use ended series in training alone.
        windows: Number of origins, as passed to fit.
        step: Distance between origins.
        cutoffs: Explicit origins in place of windows and step.

    Returns:
        All rows and the forecasts to issue. Every candidate scores the same
        rows. The final horizon of an ended series can be incomplete.
    """
    extra = _prefix(ended, history, prefix)
    names = frozenset(extra["unique_id"])
    joined = _short_series.join(prefix, extra)
    frame, _ = _ragged.checked_history(
        joined, config.freq, config.known, (), (), ()
    )
    gone = frame["unique_id"].isin(names)
    count = _origins.windows(windows, step, cutoffs)
    step = (
        config.horizon if step is None else _validation.positive(step, "step")
    )
    chosen = _origins.schedule(
        frame.loc[~gone], config.horizon, count, step, cutoffs
    )
    pairs = list(zip(chosen["unique_id"], chosen["origin"], strict=True))
    if candidates:
        pairs += _eligible(
            config, frame.loc[gone], chosen["origin"].unique(), candidates
        )
    index = pd.MultiIndex.from_tuples(pairs, names=["unique_id", "origin"])
    return joined, _origins.Requests(index, names)


def retire(config, fit, data: DataSource):
    """Moves series without new targets out of a fit before an update.

    Returns:
        The fit without them, and the new rows of the running series.
    """
    if not config.keep_ended:
        return fit, data
    source = read_data(data).reset_index(drop=True)
    panel = _short_series.panel(fit)
    names = _names([panel, source], config)
    names = names.intersection(panel["unique_id"].unique())
    if names.empty:
        return fit, source
    running = set(fit.history["unique_id"]).difference(names)
    if not running:
        raise ValueError("Every fitted series ended. Fit a new predictor")
    rows = panel.loc[panel["unique_id"].isin(names)]
    fresh = _targets(source)["unique_id"].isin(names)
    if fresh.any():
        rows = _short_gaps.append(
            rows, source.loc[fresh], config, fit.first.origin
        )
    rows = _checked(rows.reset_index(drop=True), config)
    if fit.ended is not None:
        rows = _short_series.join(fit.ended, rows)
    short = fit.short
    if short is not None:
        kept = set(short.rows["unique_id"]).difference(names)
        short = short.select(kept)
    # The members still belong to the same fit, not to a transfer.
    # pylint: disable=protected-access
    members = {
        name: dataclasses.replace(member, _reserved=fit.members[name]._reserved)
        for name, member in fit.subset(sorted(running)).members.items()
    }
    fit = dataclasses.replace(
        fit,
        history=fit.history.loc[
            ~fit.history["unique_id"].isin(names)
        ].reset_index(drop=True),
        members=members,
        ended=rows,
        short=short,
    )
    return fit, source.loc[~fresh].reset_index(drop=True)


def report(fit) -> pd.DataFrame:
    """Lists ended series with their last date and number of past windows."""
    columns = ["unique_id", "rows", "last", "windows"]
    if fit.ended is None:
        return pd.DataFrame(columns=columns)
    dates = fit.ended.groupby("unique_id")["ds"]
    windows = fit.validation.groupby("unique_id")["origin"].nunique()
    result = pd.DataFrame({"rows": dates.size(), "last": dates.max()})
    result["windows"] = windows.reindex(result.index, fill_value=0)
    return result.reset_index()[columns]
