# SPDX-License-Identifier: SUL-1.0
"""Historical release cutoffs for pooled forecasts with delayed labels."""

import dataclasses
import functools

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _neural_categories as compact
from falak_ml.forecast import _neural_future
from falak_ml.forecast import _neural_history
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _pooled
from falak_ml.forecast import _ragged
from falak_ml.forecast._neural_panel import (
    _KEYS,
    _batches,
    _training_grid,
)
from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.panel import _calendar


@dataclasses.dataclass(frozen=True)
class AsOf(_ragged.Schema):
    """Checks releases at issue time, even when prediction starts earlier."""

    cutoff: pd.Timestamp = dataclasses.field(kw_only=True)

    def future(self, data, expected, origin, leads=()):
        """Treats the first delayed target as the start of a forecast bridge."""
        if origin > self.cutoff:
            raise ValueError("Forecast bridge must start by the issue date")
        return super().future(data, expected, self.cutoff, leads)


def prefix(frame, schema, origin, width):
    """Learns categories and training eligibility from released rows alone."""
    history = frame[frame["released_at"] < origin]
    length = history.groupby("unique_id")["n_train"].transform("max")
    history = history[length >= width].copy()
    if history.empty:
        raise ValueError(
            f"Insufficient released history at {origin} for model lags"
        )
    categorical = [name for name, _ in schema.vocabulary]
    levels = _ragged.vocabulary(history, categorical)
    for key, labels in levels:
        history[key] = pd.Categorical(history[key], categories=labels).codes
    fields = AsOf(
        schema.freq,
        schema.known,
        schema.static,
        schema.past,
        levels,
        cutoff=origin,
    )
    return history, fields


def pools(history, schema, bridges):
    """Shares training when delays cannot change the eligible examples."""
    if schema.known or (history["available_at"] >= history["origin"]).any():
        return bridges.groupby(bridges)
    return [(0, bridges)]


def groups(history, fields, latest, model, gap, sample_weight):
    """Builds lag blocks with the same publication gap at past issues."""
    ends = history["unique_id"].map(latest["ds"])
    return {
        end: [
            _shift(block, fields.freq, gap)
            for block in design.blocks(
                part, fields, model, sample_weight=sample_weight
            )
        ]
        for end, part in history.groupby(ends)
    }


def _shift(block, freq, gap):
    """Keeps feature and target dates fixed, moving just the issue time."""
    if not gap:
        return block
    dates = block.training.dates
    shifted = _calendar(dates[0], len(dates) + gap, freq)[gap:]
    training = dataclasses.replace(block.training, cutoffs=shifted.to_numpy())
    return dataclasses.replace(block, training=training)


def train(grids, model, leads):
    """Fits once per issue date, or once per lead for direct forecasts."""
    training = [block.training for blocks in grids.values() for block in blocks]
    learn = functools.partial(
        _pooled.train, training, model.estimator, budget=model.training_budget
    )
    if model.strategy == "direct":
        return {h: learn((h,)) for h in leads}
    stacked = model.strategy == "stacked"
    return {0: learn(leads if stacked else (1,), stacked=stacked)}


def gaps(latest, origin, freq):
    """Checks grid alignment and bounds the gap by the longest history."""
    _calendar(origin, 1, freq)
    length = int(latest["n_train"].max())
    dates = pd.date_range(
        end=origin, periods=length, freq=_frequencies.rule(freq)
    )
    positions = dates.get_indexer(latest["origin"])
    if (positions < 0).any():
        raise ValueError("ID off the issue_at grid or delay exceeds history")
    return pd.Series(length - positions - 1, index=latest.index)


def fit_pools(
    history,
    fields,
    schema,
    latest,
    bridges,
    model,
    horizon,
    sample_weight,
    cadence,
):
    """Fits a predictor per distinct bridge with shared eligible training."""
    for gap, subset in pools(history, schema, bridges):
        plan = tuple(
            (lead + int(gap), names) for lead, names in schema.known_by_horizon
        )
        adjusted = input_scales.planned(fields, plan)
        yield from _fit_pool(
            history,
            adjusted,
            int(gap),
            latest,
            subset,
            model,
            horizon,
            sample_weight,
            cadence,
        )


def _fit_pool(
    history,
    fields,
    delay,
    latest,
    bridges,
    model,
    horizon,
    sample_weight,
    cadence,
):
    """Applies one lead selection to the pool at the requested origin."""
    grids = groups(history, fields, latest, model, delay, sample_weight)
    offsets = sorted(
        {int(b) + h for b in bridges.unique() for h in range(1, horizon + 1)}
    )
    key = delay, tuple(offsets) if model.strategy != "recursive" else ()
    fitted = cadence.get(key, fields.vocabulary, train, grids, model, offsets)
    for gap, ids in bridges.groupby(bridges).groups.items():
        # IDs with the same issue date and delay share a forecast grid.
        end = latest.loc[ids[0], "ds"]
        members = latest[latest["ds"] == end]
        leads = range(int(gap) + 1, int(gap) + horizon + 1)
        fits = [fitted[0]] if 0 in fitted else [fitted[h] for h in leads]
        predictor = FittedRegression(
            model,
            fields,
            tuple(members.index),
            leads,
            tuple(estimator for estimator, _ in fits),
            tuple(rows for _, rows in fits),
            design.context(grids[end], model.spec),
            members["origin"].iloc[0],
            members["y"].to_numpy(),
        ).subset(list(ids))
        yield int(gap), predictor


def neural(
    history,
    fields,
    latest,
    bridges,
    recipe,
    horizon,
    features_table,
    backend,
    cadence,
    sample_weight=None,
):
    """Trains on schedule and advances requested IDs to the issue date."""
    origin = fields.cutoff
    fields = compact.encoding(fields, recipe.static_embeddings)
    _neural_history.cutoff(history, fields, origin)
    if recipe.validation_windows:
        _neural_history.check_ends(history)

    def train_network():
        grid = _training_grid(history, fields, recipe.calendar, sample_weight)
        return errors.call(
            "fit", backend.train, recipe, grid, history, fields.freq
        )

    network, _ = cadence.get(None, fields.vocabulary, train_network)
    selected = history[history["unique_id"].isin(bridges.index)]
    frame = selected.groupby("unique_id").tail(recipe.context)
    ends = latest.loc[bridges.index, "origin"].sort_index()
    keys = _neural_future.dates(ends, horizon, fields.freq, origin)
    future = features_table
    if future is not None:
        future = keys.merge(future, on=_KEYS, how="left", validate="1:1")
    for grid, _ in _batches(frame, keys, origin, fields, recipe, future):
        values = errors.call("predict", backend.predict, recipe, network, grid)
        result = values[values["ds"] >= origin].copy()
        result["origin"] = origin
        result["horizon"] = result.groupby("unique_id").cumcount() + 1
        ids = result["unique_id"]
        result["reference"] = ids.map(latest["y"])
        result["bridge"] = ids.map(bridges)
        result["train_end"] = ids.map(latest["ds"])
        result["n_train"] = ids.map(latest["n_train"])
        yield result
