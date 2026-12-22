# SPDX-License-Identifier: SUL-1.0
"""Move a predictor to a new panel without changing its selection evidence."""

import copy
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _ended
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _ragged
from falak_ml.forecast import _series_split
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.panel import _calendar

# Members record every ID used before the latest transfer.
# pylint: disable=protected-access

_TARGETS = ["unique_id", "ds", "y", "available_at"]


def _targets(history: pd.DataFrame) -> pd.DataFrame:
    """Selects outcomes along with any marks for replaced values."""
    return history.filter(items=[*_TARGETS, _short_gaps.FILLED])


def apply(
    fit: fitting.Fit, history: pd.DataFrame, use_source_calibration: bool
) -> fitting.Fit:
    """Initializes each candidate with its own lags, scaling and state."""
    if not isinstance(use_source_calibration, bool):
        raise ValueError("use_source_calibration must be a boolean")
    if use_source_calibration and fit.calibration is None:
        raise ValueError("Set calibration_windows > 0 when calling fit")
    seen = frozenset() if fit.ended is None else set(fit.ended["unique_id"])
    members = {
        name: dataclasses.replace(
            member, _reserved=member._reserved.union(seen)
        ).transfer(history)
        for name, member in fit.members.items()
    }
    source = fit.calibration_history
    if source is None and fit.calibration is not None:
        # The original targets are needed to verify calibration on reload.
        # Keep only the reserved dates, even after further transfers. Series
        # can have joined or left the shared history since then.
        dates, names = fit.calibration["ds"], fit.calibration["unique_id"]
        rows = _series_split.together(fit)
        selected = rows["ds"].between(dates.min(), dates.max())
        selected &= rows["unique_id"].isin(names)
        source = _targets(rows).loc[selected].reset_index(drop=True)
    return dataclasses.replace(
        fit,
        members=members,
        history=history,
        short=None,
        ended=None,
        calibration_history=source,
        use_source_calibration=use_source_calibration,
    )


def start(config, fit, history: DataSource, calibrate: bool) -> fitting.Fit:
    """Moves to new series, keeping those below the minimum separate."""
    history, _, apart = _series_split.split(config, history)
    fit = apply(fit, config.normalize(history), calibrate)
    return dataclasses.replace(fit, short=apart.short, ended=apart.ended)


def _check_next(fit: fitting.Fit, rows: pd.DataFrame) -> None:
    """Names the dates or series that keep new rows from fitting on."""
    known, given = set(fit.history["unique_id"]), set(rows["unique_id"])
    for text, names in (
        ("Updates need rows for every series. None for", known - given),
        ("Updates must hold the fitted series, not", given - known),
    ):
        if names:
            shown = ", ".join(sorted(names)[:3])
            more = f" and {len(names) - 3} more" if len(names) > 3 else ""
            raise ValueError(f"{text} {shown}{more}")
    origin = fit.first.origin
    first = rows.sort_values("ds").drop_duplicates("unique_id")
    if (first["ds"] != origin).any():
        raise _short_gaps.misplaced(first[first["ds"] != origin], origin)


def advance(
    config: fitting.Config,
    fit: fitting.Fit,
    data: DataSource,
    retrain: bool,
) -> fitting.Fit:
    """Adds released rows to every member and optionally trains again."""
    fit, data = _ended.retire(config, fit, data)
    if config.max_gap:
        new = _short_gaps.extend(
            _short_series.panel(fit), data, config, fit.first.origin
        )
    else:
        new = config.normalize(data)
    short = fit.short
    if short is not None:
        new, short = short.advance(new)
    _check_next(fit, new)
    members = {
        name: copy.copy(member).update(new)
        for name, member in fit.members.items()
    }
    history = pd.concat([fit.history, new], ignore_index=True)
    history.sort_values(["unique_id", "ds"], ignore_index=True, inplace=True)
    fit = dataclasses.replace(
        fit, history=history, members=members, short=short
    )
    return retrained(config, fit) if retrain else fit


def retrained(config: fitting.Config, fit: fitting.Fit) -> fitting.Fit:
    """Refits every member, now also on series that reached the minimum."""
    history, _, short = _short_series.split(config, _short_series.panel(fit))
    fit = dataclasses.replace(fit, history=history, short=short)
    return dataclasses.replace(fit, members=refit(config, fit, history))


def refit(
    config: fitting.Config, fit: fitting.Fit, history: pd.DataFrame
) -> dict[str, fitting.Member]:
    """Refits on the active panel without allowing reuse of former IDs."""
    members = config.refit(history, fit.recipes, ended=fit.ended)
    reserved = fit.first._reserved
    if not reserved:
        return members
    return {
        name: dataclasses.replace(member, _reserved=reserved)
        for name, member in members.items()
    }


def _original(
    fit: fitting.Fit, active: set[str], reserved: frozenset[str]
) -> set[str]:
    """Finds the series whose forecasts selected or calibrated the models."""
    evidence = fit.calibration if fit.validation.empty else fit.validation
    if evidence is None:
        return set() if reserved else active
    original = set(evidence["unique_id"])
    if fit.ended is not None and not reserved:
        original -= set(fit.ended["unique_id"])
    if not reserved and _short_gaps.FILLED in fit.history:
        # A series without any known value on the validation dates has no rows.
        blank = fit.history[_short_gaps.FILLED].to_numpy(dtype=bool)
        original |= set(fit.history.loc[blank, "unique_id"])
    return original


def _check_settings(fit: fitting.Fit, reserved: frozenset[str]) -> None:
    if not isinstance(fit.use_source_calibration, bool) or (
        fit.use_source_calibration and fit.calibration_history is None
    ):
        raise ValueError("Invalid transfer calibration setting")
    if any(member._reserved != reserved for member in fit.members.values()):
        raise ValueError("Inconsistent transfer history across members")


def _check_calendars(source: pd.DataFrame, freq: str) -> None:
    """Allows an early end only if the rest of a series is complete."""
    last = source.groupby("unique_id")["ds"].transform("max")
    ended = last < source["ds"].max()
    _ragged.Schema(freq, (), (), (), ()).history(source[~ended])
    if ended.any():
        _ragged.checked_history(source[ended], freq, (), (), (), ())


def _check_source(fit: fitting.Fit, freq: str) -> None:
    """Matches the retained source history with its calibration errors."""
    source = fit.calibration_history
    if (fit.calibration is None) != (source is None):
        raise ValueError("Inconsistent transfer calibration history")
    if source is None:
        return
    if (
        list(source.columns) != list(_targets(fit.history).columns)
        or set(source["unique_id"]) != set(fit.calibration["unique_id"])
        or source["ds"].min() != fit.calibration["ds"].min()
        or source["ds"].max() != fit.calibration["ds"].max()
    ):
        raise ValueError("Unexpected transfer calibration history")
    _check_calendars(source, freq)


def check(fit: fitting.Fit, freq: str, horizon: int) -> None:
    """Validates the separation between source evidence and live data."""
    reserved = fit.first._reserved
    active = set(fit.history["unique_id"])
    original = _original(fit, active, reserved)
    _check_settings(fit, reserved)
    if not reserved:
        grown = fit.short is not None and original <= active
        if (
            fit.calibration_history is not None
            or active != original
            and not grown
        ):
            raise ValueError("Unexpected transfer history")
        return
    if not reserved.isdisjoint(active):
        raise ValueError("Inconsistent transfer IDs")
    if active == original and fit.calibration is None:
        _check_target(fit, freq, horizon)
    elif not original <= reserved:
        raise ValueError("Inconsistent transfer IDs")
    _check_source(fit, freq)


def _check_target(fit: fitting.Fit, freq: str, horizon: int) -> None:
    """Verifies target-selection evidence against the active panel."""
    evidence = fit.validation
    history = fit.history.sort_values(["unique_id", "ds"])
    ids = sorted(history["unique_id"].unique())
    origins = evidence["origin"].unique()
    dates = pd.concat(
        [
            pd.DataFrame(
                {
                    "origin": origin,
                    "ds": _calendar(origin, horizon, freq),
                    "horizon": range(1, horizon + 1),
                }
            )
            for origin in origins
        ],
        ignore_index=True,
    )
    grid = dates.merge(pd.DataFrame({"unique_id": ids}), how="cross")
    grid = grid.merge(
        history.filter(items=[*_TARGETS, "known_at"]).rename(
            columns={"y": "actual"}
        ),
        on=["unique_id", "ds"],
        how="left",
    )
    previous = history[["unique_id", "ds"]].rename(columns={"ds": "origin"})
    grouped = history.groupby("unique_id")
    previous["reference"] = grouped["y"].shift()
    releases = grouped["available_at"].cummax()
    previous["released"] = releases.groupby(history["unique_id"]).shift()
    grid = grid.merge(previous, on=["unique_id", "origin"], how="left")
    grid = _short_gaps.scored(grid, history)
    expected = len(grid) * evidence["model"].nunique()
    if len(evidence) != expected or evidence.isna().any().any():
        raise ValueError("Incomplete transfer evidence")
    if not (grid["released"] < grid["origin"]).all() or (
        "known_at" in grid and not (grid["known_at"] < grid["origin"]).all()
    ):
        raise ValueError("Unreleased transfer evidence")
    order = ["origin", "unique_id", "horizon"]
    grid = grid.sort_values(order, ignore_index=True)
    frames = {}
    columns = [*order, "ds", "actual", "reference", "available_at"]
    for name, table in evidence.groupby("model"):
        frame = table.sort_values(order, ignore_index=True)
        if not frame[columns].eq(grid[columns]).all().all():
            raise ValueError("Inconsistent transfer evidence")
        frames[name] = frame
    expected_blend = fitting.combine(frames, fit.counts)
    if not np.allclose(
        expected_blend["prediction"],
        frames["ensemble"]["prediction"],
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("Inconsistent transfer votes")
