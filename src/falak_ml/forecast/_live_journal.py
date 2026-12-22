# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2018-2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4, timeseries/trainer/trainer.py (update).
# Modified to verify issued forecasts and wait for released outcomes.
"""Record actual point forecasts and resolve them against published targets."""

# Access the managed predictor state without exposing mutable internals.
# pylint: disable=protected-access

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _predictor_fit
from falak_ml.forecast import _predictor_stages
from falak_ml.forecast import _preferred
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import scoring


@dataclasses.dataclass(frozen=True)
class Options:
    """Bounds for selecting votes and a cadence in successful update calls."""

    min_windows: int
    max_windows: int | None
    ensemble_size: int
    refit_every: int | None
    seed_validation: bool = False

    def __post_init__(self):
        settings = dataclasses.asdict(self)
        if not isinstance(settings.pop("seed_validation"), bool):
            raise ValueError("seed_validation must be a boolean")
        for name, value in settings.items():
            if value is None and name in ("refit_every", "max_windows"):
                continue
            object.__setattr__(self, name, _validation.positive(value, name))
        if self.max_windows and self.max_windows < self.min_windows:
            raise ValueError("max_windows must be at least min_windows")
        if self.ensemble_size > 10000:
            raise ValueError("ensemble_size cannot exceed 10000")


def grid(history, origin, config):
    """Reconstruct issued keys from rows visible at the original boundary."""
    earlier = history.loc[history["ds"] < origin]
    last = earlier.groupby("unique_id", sort=True).tail(1)
    if (
        len(last) != history["unique_id"].nunique()
        or last["ds"].nunique() != 1
        or panel._calendar(last["ds"].iat[0], 2, config.freq)[1] != origin
        or not earlier["available_at"].lt(origin).all()
    ):
        raise ValueError("Missing or unreleased history at live origin")
    steps = config.horizon
    dates = panel._calendar(origin, steps, config.freq)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(last["unique_id"].to_numpy(), steps),
            "ds": np.tile(dates.to_numpy(), len(last)),
            "origin": origin,
            "horizon": np.tile(
                np.arange(1, steps + 1, dtype=np.int64), len(last)
            ),
            "reference": np.repeat(last["y"].to_numpy(), steps),
        }
    )


def forecasts(journal, history):
    """Keep every issued forecast, leaving unpublished outcomes missing."""
    rows = [event.issued for event in journal if event.issued is not None]
    if not rows:
        return pd.DataFrame(
            columns=[
                "unique_id",
                "ds",
                "origin",
                "horizon",
                "reference",
                "prediction",
                "model",
                "actual",
                "available_at",
            ]
        )
    available = history.loc[
        (history["available_at"] < journal[-1].origin)
        & (history["ds"] < journal[-1].origin),
        ["unique_id", "ds", "y", "available_at"],
    ].rename(columns={"y": "actual"})
    return pd.concat(rows, ignore_index=True).merge(
        available, on=["unique_id", "ds"], how="left", validate="many_to_one"
    )


def complete(rows):
    """Exclude an entire origin if a single label is still pending."""
    incomplete = rows.loc[rows["actual"].isna(), "origin"]
    return rows.loc[~rows["origin"].isin(incomplete)].reset_index(drop=True)


def favorite(state) -> str | None:
    """Names the model that the original fit kept unless a rival won."""
    name = None if state.choice is None else state.choice.preferred
    return name if name in state.members else None


@dataclasses.dataclass(frozen=True)
class Event:
    """One decision and, if requested, its original panel predictions."""

    origin: pd.Timestamp
    counts: dict[str, int]
    windows: int = 0
    refit: bool = False
    issued: pd.DataFrame | None = None
    reason: str = ""

    def weights(self, names):
        """Return normalized votes including members with no votes."""
        total = sum(self.counts.values())
        return {name: self.counts.get(name, 0) / total for name in names}

    def issue(self, frames):
        """Freeze the deployed blend before any outcomes are observed."""
        blend = _predictor_fit.combine(frames, self.counts)
        rows = pd.concat([*frames.values(), blend], ignore_index=True)
        if not np.isfinite(rows["prediction"].to_numpy()).all():
            raise ValueError("Nonfinite live predictions")
        return dataclasses.replace(self, issued=rows), blend


def _check_provenance(rows, history, anchor):
    """Check leads, released training prefixes and labels against history."""
    series = history.groupby("unique_id", sort=False)
    indexed = history.assign(
        position=series.cumcount() + 1,
        published=series["available_at"].cummax(),
    )
    if "known_at" in history:
        indexed["known_through"] = series["known_at"].cummax()
    indexed = indexed.set_index(["unique_id", "ds"])

    def at(column):
        keys = pd.MultiIndex.from_frame(rows[["unique_id", column]])
        return indexed.reindex(keys).reset_index(drop=True)

    observed = at("ds")
    prefix = at("train_end")
    positions = at("origin")["position"] - 1
    if (
        not rows["available_at"].lt(anchor).all()
        or (
            "known_through" in observed
            and not observed["known_through"].lt(rows["origin"]).all()
        )
        or not prefix["published"].lt(rows["origin"]).all()
        or not prefix["position"].eq(rows["n_train"]).all()
        or not prefix["y"].eq(rows["reference"]).all()
        or not observed["y"].eq(rows["actual"]).all()
        or not observed["available_at"].eq(rows["available_at"]).all()
        or not observed["position"].eq(positions + rows["horizon"]).all()
        or not rows["bridge"].ge(0).all()
        or not positions.eq(rows["n_train"] + rows["bridge"]).all()
    ):
        raise ValueError("Validation evidence disagrees with released history")


def seed(state, anchor, options, config):
    """Reconstruct complete, aligned validation panels at the initial cutoff."""
    if not options.seed_validation:
        return None
    rows = state.validation
    if state.calibration is not None or state.stages or rows.empty:
        raise ValueError("Seeding requires ordinary, uncalibrated validation")
    scoring.check_times(rows, history=True)
    metadata = ["n_train", "train_end", "bridge", "reference"]
    if not set(metadata).issubset(rows) or rows[metadata].isna().any().any():
        raise ValueError("Missing validation provenance")
    origins = sorted(rows["origin"].unique())
    if options.max_windows is None and len(origins) < options.min_windows:
        raise ValueError("Fewer validation origins than min_windows")
    names = [*state.members, "ensemble"]
    ids = state.history["unique_id"].unique()
    keys = ["model", "origin", "unique_id", "horizon"]
    if (
        len(rows) != len(names) * len(origins) * len(ids) * config.horizon
        or rows.duplicated(keys).any()
    ):
        raise ValueError("Expected complete validation panels")
    expected = pd.MultiIndex.from_product(
        [names, origins, ids, range(1, config.horizon + 1)], names=keys
    )
    aligned = rows.set_index(keys).reindex(expected).reset_index()
    if aligned["prediction"].isna().any():
        raise ValueError("Validation panels disagree with deployed members")
    _check_provenance(aligned, state.history, anchor)
    if (
        aligned.drop_duplicates(subset=[*keys[1:], *metadata])
        .duplicated(keys[1:])
        .any()
    ):
        raise ValueError("Validation members disagree on training history")
    frames = _predictor_stages.frames(aligned)
    expected_blend = _predictor_fit.combine(frames, state.counts)
    if not np.allclose(
        expected_blend["prediction"],
        frames["ensemble"]["prediction"],
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("Inconsistent validation blend")
    return aligned.loc[aligned["model"].ne("ensemble")].drop(
        columns=["n_train", "train_end", "bridge"]
    )


def selection(journal, history, options, initial):
    """Slide validation panels out as complete live panels arrive."""
    rows = complete(forecasts(journal, history))
    origins = rows["origin"].unique()
    if len(origins) < options.min_windows:
        return rows.iloc[:0]
    rows = rows.loc[rows["model"].ne("ensemble")]
    # See THIRD_PARTY_NOTICES.md. One release can complete several windows.
    limit = options.max_windows
    if initial is not None:
        previous = initial["origin"].unique()
        limit = limit or len(previous)
        keep = min(len(previous), limit - len(origins))
        if keep > 0:
            retained = initial.loc[initial["origin"].isin(previous[-keep:])]
            return pd.concat([retained[list(rows)], rows], ignore_index=True)
    if limit:
        rows = rows.loc[rows["origin"].isin(origins[-limit:])]
    return rows.reset_index(drop=True)


def advance(
    journal, history, origin, options, objective, initial, preferred=None
):
    """Fit the next blend on resolved windows without changing past votes."""
    if origin <= journal[-1].origin:
        raise ValueError("Live updates require increasing origins")
    refit = bool(
        options.refit_every and len(journal) % options.refit_every == 0
    )
    event = Event(
        origin, journal[-1].counts, refit=refit, reason="Waiting for outcomes."
    )
    data = selection([*journal, event], history, options, initial)
    if data.empty:
        return event
    _, counts, _ = _predictor_stages.select(
        data, options.ensemble_size, objective, None
    )
    blending = _preferred.Blending(
        _predictor_stages.select,
        _predictor_fit.combine,
        objective,
        options.ensemble_size,
    )
    counts, choice = _preferred.votes(data, counts, preferred, blending)
    return dataclasses.replace(
        event,
        counts=counts,
        windows=data["origin"].nunique(),
        reason=choice.reason,
    )
