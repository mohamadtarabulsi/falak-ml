# SPDX-License-Identifier: SUL-1.0
"""Evaluates direct neural paths that skip dates after each issue."""

from __future__ import annotations

import numpy as np
import pandas as pd

from falak_ml.forecast import _neural_sampling
from falak_ml.forecast import _neural_windows
from falak_ml.forecast import _observed
from falak_ml.forecast import _output
from falak_ml.forecast import _validation
from falak_ml.forecast.fitted import _training_leads

_KEYS = ["unique_id", "ds"]


def _history(history, known):
    """Restores the observed roles and timestamps for an ordinary fit."""
    frame, _ = _observed.attach(history)
    frame = frame.assign(
        available_at=history.attrs.get("forecast_releases", history["ds"])
    )
    if known:
        frame["known_at"] = history.attrs["forecast_known_at"]
    frame.attrs.clear()
    return frame.sort_values(_KEYS, ignore_index=True)


def _paths(fitted, history, future, block, count, seed):
    """Generates samples in series, time, then path order."""
    schedule = None
    if fitted.known:
        columns = [*_KEYS, *fitted.known, "known_at"]
        schedule = future[columns]
    rows = fitted.predict_samples(
        history,
        horizon=block,
        num_samples=count,
        seed=seed,
        future=schedule,
    )
    return rows.sort_values([*_KEYS, "sample"], ignore_index=True)


def _calibrate(fitted, sampler, frame, splits, periods, origin, raw, block):
    """Ranks the held-out targets using the same gap as the outer forecast."""
    shift = fitted.recipe.output_chunk_shift
    rng = np.random.default_rng(sampler.seed)
    evidence = []
    ranks = []
    for stop, start in splits:
        target = frame[frame.ds.isin(periods[start : start + block])]
        retrospective = _paths(
            fitted,
            frame[frame.ds < periods[stop]],
            target,
            block,
            sampler.count,
            int(rng.integers(0, 2**32)),
        )
        actual = target["y"].to_numpy().reshape(-1, block)
        draws = retrospective.prediction.to_numpy().reshape(
            -1, block, sampler.count
        )
        ranks.append(_neural_sampling.randomized_ranks(actual, draws, rng))
        evidence.append(
            target[[*_KEYS, "available_at"]].assign(
                origin=origin,
                calibration_origin=periods[stop],
                context_end=periods[stop - 1],
                horizon=np.tile(
                    shift + np.arange(1, block + 1, dtype=np.int64), len(actual)
                ),
                actual=actual.ravel(),
                raw_median=np.median(draws, axis=-1).ravel(),
                rank=ranks[-1].ravel(),
            )
        )
    paths = raw.prediction.to_numpy().reshape(-1, block, sampler.count)
    adjusted = _neural_sampling.adjust_ranks(paths, np.stack(ranks), rng)
    return raw.assign(prediction=adjusted.ravel()), evidence


def simulate(
    data,
    model,
    recipe,
    sampler,
    *,
    horizon,
    windows,
    step,
    freq,
    known,
    past,
    static,
    categorical,
    max_history,
):
    """Backtests direct paths without generating values in the skipped gap."""
    if isinstance(horizon, (str, bytes)):
        raise ValueError("Expected a step count or increasing leads")
    shift = recipe.output_chunk_shift
    requested = _training_leads(horizon, "direct")
    block = requested[-1]
    if block > recipe.block_size:
        raise ValueError("Shifted horizon must fit within block_size")
    leads = tuple(shift + n for n in requested)
    if windows is None and step is not None:
        raise ValueError("step requires windows")
    count = 0 if windows is None else _validation.positive(windows, "windows")
    data = _observed.prepare(data, freq, known, past, static, categorical)
    if model is not recipe and (
        model.freq != data.freq or set(model.known) != set(data.known)
    ):
        raise ValueError("Expected matching frequency and known inputs")
    origins = _output.schedule(
        data, leads[-1], count, block if step is None else step, windows is None
    )
    inputs = data.all_rows if data.known else None
    originals, calibrated, evidence = [], [], []
    for origin in origins:
        history, future = data.window(
            origin, leads[-1], max_history=max_history, include_releases=True
        )
        if future.ds.nunique() != leads[-1]:
            raise ValueError("Shifted prediction requires timely history")
        scored = _output.annotate(
            future[_KEYS].copy(), history, origin, leads[-1]
        )
        targets = scored[scored.horizon > shift]
        schedule = None
        if inputs is not None:
            schedule = targets[_KEYS].merge(inputs, on=_KEYS, validate="1:1")
        if count:
            truth = data.frame.rename(columns={"y": "actual"})
            scored = scored.merge(
                truth[[*_KEYS, "actual", "available_at"]],
                on=_KEYS,
                validate="1:1",
            )
        scored = scored[scored.horizon.isin(leads)]
        frame = _history(history, data.known)
        periods = pd.DatetimeIndex(frame.ds.unique()).sort_values()
        splits = _neural_windows.splits(
            history,
            sampler.calibration_windows,
            block,
            bool(data.known),
            shift=shift,
            stride=sampler.calibration_stride,
        )
        first = periods[splits[0][0]] if splits else origin
        fitted = model
        if model is recipe:
            fitted = recipe.fit(
                frame[frame.ds < first],
                freq=data.freq,
                known=data.known,
                past=past,
                static=static,
                categorical=categorical,
            )
        elif model.cutoff >= first:
            raise ValueError("Prediction must follow the training cutoff")
        raw = _paths(
            fitted, frame, schedule, block, sampler.count, sampler.seed
        )
        originals.append(
            scored.merge(raw, on=_KEYS, validate="1:m").assign(model="raw")
        )
        if splits:
            adjusted, audit = _calibrate(
                fitted, sampler, frame, splits, periods, origin, raw, block
            )
            calibrated.append(
                scored.merge(adjusted, on=_KEYS, validate="1:m").assign(
                    model="calibrated"
                )
            )
            evidence.extend(audit)
    paths = pd.concat(originals, ignore_index=True)
    if not calibrated:
        return paths, None, pd.DataFrame()
    audit = pd.concat(evidence, ignore_index=True)
    return (
        paths,
        pd.concat(calibrated, ignore_index=True),
        audit[audit.horizon.isin(leads)].reset_index(drop=True),
    )
