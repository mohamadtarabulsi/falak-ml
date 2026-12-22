# SPDX-License-Identifier: SUL-1.0
"""Builds pooled training windows and prediction bridges for neural models."""

from __future__ import annotations

import dataclasses
import json
import zipfile

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _neural_custom
from falak_ml.forecast import _neural_categories as compact
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast._regression_features import _calendar as cycles
from falak_ml.forecast.data import read_data
from falak_ml.forecast.panel import _calendar, _normalize
from falak_ml.forecast._ragged import checked_history

VERSION = 1
_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True)
class Grid(features.Panel):
    """Right-aligned panel with lengths excluding structural padding."""

    lengths: np.ndarray
    layout: tuple[int, int]
    weights: np.ndarray | None = None
    categories: tuple[tuple[str, int], ...] = ()


def categories(schema: _ragged.Schema) -> tuple[tuple[str, int], ...]:
    """Returns category counts in the order used by the input channels."""
    return tuple((key, len(levels)) for key, levels in schema.vocabulary)


def layout(schema: _ragged.Schema) -> tuple[int, int]:
    """Counts observed and static channels excluded from centering."""
    past = len(schema.past) + bool(schema.past)
    fixed = len(schema.static) + sum(size for _, size in compact.widths(schema))
    return past, fixed


def restore(meta: dict, freq: str, known: list) -> _ragged.Schema:
    """Restores the channel order, including one-hot category levels."""
    extra = meta.get("fields", {})
    if not isinstance(extra, dict):
        raise ValueError("Invalid fields")
    vocabulary = tuple((k, tuple(v)) for k, v in extra.get("vocabulary", []))
    schema = _ragged.Schema(
        freq,
        tuple(known),
        tuple(extra.get("static", [])),
        tuple(extra.get("past", [])),
        vocabulary,
    )
    names = [*known, *schema.static, *schema.past]
    for name, labels in vocabulary:
        names.append(name)
        if (
            not labels
            or tuple(sorted(set(labels))) != labels
            or any(type(v) not in (int, str) for v in labels)
        ):
            raise ValueError("Invalid category levels")
    if len(set(names)) != len(names) or not all(
        isinstance(key, str) and key.strip() for key in names
    ):
        raise ValueError("Invalid neural feature names")
    return schema


def _encode(frame, schema):
    """Uses the fitted vocabulary even when predicting a subset of IDs."""
    for key, levels in schema.vocabulary:
        codes = pd.Categorical(frame[key], categories=levels).codes
        if (codes < 0).any():
            raise ValueError(f"Static feature {key} has an unknown category")
        frame[key] = codes


def _compress(values):
    """Preserves constant or binary channels without panel-wide fitting."""
    return np.sign(values) * np.log1p(np.abs(values))


def _channels(frame, schema, calendar, observed):
    parts = [frame[list(schema.known)].to_numpy(dtype=float)]
    if calendar:
        parts.append(cycles(pd.DatetimeIndex(frame["ds"])))
    if schema.past:
        if observed:
            past = frame[list(schema.past)].to_numpy(dtype=float)
            parts.extend([_compress(past), np.ones(len(frame))])
        else:
            parts.append(np.zeros((len(frame), len(schema.past) + 1)))
    fixed = schema.fixed(frame)
    size = len(schema.static)
    fixed[:, :size] = _compress(fixed[:, :size])
    return np.column_stack([*parts, fixed])


def _training_grid(frame, schema, calendar, sample_weight=None, after=None):
    """Places each series on its own time axis, ending at the last column."""
    grouped = frame.groupby("unique_id", sort=False)
    lengths = grouped.size().to_numpy()
    count = int(lengths.max())
    positions = (
        grouped.ngroup().to_numpy(),
        count - 1 - grouped.cumcount(ascending=False).to_numpy(),
    )
    targets = np.zeros((len(lengths), count))
    targets[positions] = frame["y"].to_numpy()
    channels = _channels(frame, schema, calendar, True)
    values = np.zeros((*targets.shape, channels.shape[1]))
    values[positions] = channels
    weights = None
    if sample_weight is not None:
        weights = np.zeros_like(targets)
        weights[positions] = frame[sample_weight].to_numpy()
    if after is not None:
        if weights is None:
            weights = np.ones_like(targets)
        weights[positions] *= (frame["available_at"] > after).to_numpy()
    return Grid(
        targets,
        values,
        frame[_KEYS].iloc[:0],
        0,
        lengths,
        layout(schema),
        weights,
        categories(schema),
    )


def _cutoff(frame, schema, origin):
    """Checks the releases governing both observed targets and side inputs."""
    cutoff = frame["available_at"].max()
    if cutoff >= origin:
        raise ValueError("available_at must be strictly before origin")
    if schema.known:
        cutoff = max(cutoff, frame["known_at"].max())
        if cutoff >= origin:
            raise ValueError("known_at must be strictly before origin")
    return cutoff


def training(
    data,
    freq,
    known,
    static,
    categorical,
    past,
    recipe,
    sample_weight=None,
    *,
    fitted_fields=None,
    after=None,
):
    """Checks pooled inputs, retaining the dense prefix and resume contract."""
    source = read_data(data)
    known = tuple(sorted(_ragged.names(known)))
    base = _normalize(source, known)
    ends = base.groupby("unique_id")["ds"].agg(["min", "max"])
    if not (static or categorical or past) and ends.nunique().max() == 1:
        prepared = panel.prepare(source, freq=freq, known=known)
        frame = prepared.frame
        origin = prepared.next_date
        late = frame.loc[frame["available_at"] >= origin, "ds"]
        if not late.empty:
            frame = frame[frame["ds"] < late.min()]
        if frame.empty:
            raise ValueError("No common published history before origin")
        schema = _ragged.Schema(freq, known, (), (), ())
        signature = freq
    else:
        frame, schema = checked_history(
            source, freq, known, static, categorical, past
        )
        origin = frame["origin"].max()
        if recipe.validation_windows and ends["max"].nunique() > 1:
            raise ValueError("Internal validation requires common end dates")
        schema = fitted_fields or schema
        _encode(frame, schema)
        signature = json.dumps(dataclasses.asdict(schema))
    schema = compact.encoding(schema, recipe.static_embeddings)
    cutoff = _cutoff(frame, schema, origin)
    frame = _sample_weights.align(
        source,
        frame,
        sample_weight,
        features=(*known, *past, *static, *categorical),
    )
    grid = _training_grid(frame, schema, recipe.calendar, sample_weight, after)
    return grid, frame, signature, schema, cutoff


def _dates(ends, horizon, freq, origin):
    """Aligns series to the latest origin with an explicit recursive bridge."""
    pieces = []
    for key, start in ends.items():
        # Bound the date range even for an erroneous sub-second frequency.
        offset = _frequencies.rule(freq)
        if isinstance(offset, pd.offsets.Tick):
            gap, phase = divmod(origin.value - start.value, offset.nanos)
            if phase or gap > 1_000_000:
                raise ValueError("Expected aligned dates within bridge limit")
        else:
            gap = (
                len(pd.date_range(start, origin, freq=_frequencies.rule(freq)))
                - 1
            )
        dates = _calendar(start, gap + horizon, freq)
        if dates[gap] != origin:
            raise ValueError("Expected series on aligned dates")
        pieces.append(pd.DataFrame({"unique_id": key, "ds": dates}))
    return pd.concat(pieces, ignore_index=True)


def plan(fitted, history, horizon):
    """Checks available inputs and produces keys for all forecast steps."""
    horizon = _validation.positive(horizon, "horizon")
    schema = fitted.fields
    frame, _ = checked_history(
        history,
        schema.freq,
        schema.known,
        schema.static,
        tuple(k for k, _ in schema.vocabulary),
        schema.past,
    )
    _encode(frame, schema)
    grouped = frame.groupby("unique_id", sort=False)
    ends = grouped["origin"].max()
    origin = ends.max()
    if origin <= fitted.cutoff:
        raise ValueError("Prediction must follow the training cutoff")
    _cutoff(frame, schema, origin)
    context = fitted.recipe.context
    if grouped.size().min() < context:
        raise ValueError(f"Prediction needs {context} periods per series")
    shift = fitted.recipe.output_chunk_shift
    if shift:
        if ends.nunique() > 1:
            raise ValueError("Shifted inference requires a common history end")
        if horizon > fitted.recipe.block_size:
            raise ValueError("Shifted horizon must fit within block_size")
    keys = _dates(ends, horizon + shift, schema.freq, origin)
    if shift:
        keys = (
            keys.groupby("unique_id", sort=False)
            .tail(horizon)
            .reset_index(drop=True)
        )
    return grouped.tail(context), keys, origin


def prediction(fitted, history, horizon, future):
    """Yields batches of IDs needing the same number of recursive steps."""
    frame, keys, origin = plan(fitted, history, horizon)
    yield from _batches(
        frame, keys, origin, fitted.fields, fitted.recipe, future
    )


def _batches(frame, keys, origin, schema, recipe, future):
    """Converts one issue date to one dense input grid per bridge length."""
    schedule = schema.future(keys if future is None else future, keys, origin)
    static = [*schema.static, *(k for k, _ in schema.vocabulary)]
    constants = frame.drop_duplicates("unique_id").set_index("unique_id")
    for name in static:
        schedule[name] = schedule["unique_id"].map(constants[name])
    calendar = recipe.calendar
    periods = schedule.groupby("unique_id", sort=False).size()
    for length, group in periods.groupby(periods):
        ids = group.index
        before = frame[frame["unique_id"].isin(ids)]
        after = schedule[schedule["unique_id"].isin(ids)]
        past = _channels(before, schema, calendar, True)
        ahead = _channels(after, schema, calendar, False)
        size = len(ids)
        width = past.shape[1]
        values = np.concatenate(
            (
                past.reshape(size, recipe.context, width),
                ahead.reshape(size, length, width),
            ),
            axis=1,
        )
        grid = features.Panel(
            before["y"].to_numpy(dtype=float, copy=True).reshape(size, -1),
            values,
            after[_KEYS].reset_index(drop=True),
            int(length),
        )
        yield grid, origin


def predict(fitted, history, horizon, future, inference):
    """Returns complete future rows, excluding the intermediate bridge."""
    forecasts = []
    for grid, origin in prediction(fitted, history, horizon, future):
        frame = inference(grid)
        forecasts.append(frame[frame["ds"] >= origin])
    return pd.concat(forecasts, ignore_index=True).sort_values(
        _KEYS, ignore_index=True
    )


def metadata(meta, version):
    """Checks an inference archive and restores its release boundary."""
    freq = meta["freq"]
    known = meta["known"]
    cutoff = pd.Timestamp(meta["cutoff"])
    if (
        meta["version"] != version
        or not isinstance(meta["recipe"], dict)
        or not isinstance(freq, str)
        or _frequencies.rule(freq).n < 1
        or not isinstance(known, list)
        or not all(isinstance(name, str) for name in known)
        or known != sorted(set(known))
        or pd.isna(cutoff)
        or cutoff.tz is not None
    ):
        raise ValueError("Invalid metadata")
    schema = restore(meta, freq, known)
    schema = compact.encoding(schema, meta["recipe"].get("static_embeddings"))
    return schema, cutoff


def save(fitted, network, path, version):
    """Persists numeric tensors and the complete input vocabulary."""
    save_weights(
        fitted.recipe,
        fitted.fields,
        fitted.cutoff,
        network.state_dict(),
        path,
        version,
    )


def save_weights(recipe, fields, cutoff, state, path, version=VERSION, **more):
    """Writes CPU tensors without requiring a second network instance."""
    encoded = json.dumps(
        {
            "version": version,
            "recipe": _neural_custom.metadata(recipe),
            "freq": fields.freq,
            "known": fields.known,
            "fields": dataclasses.asdict(fields),
            "cutoff": cutoff.isoformat(),
            **more,
        }
    )
    weights = {key: value.numpy() for key, value in state.items()}
    with open(path, "wb") as stream:
        np.savez(stream, metadata=encoded, **weights)


def load(path, version, factory, backend):
    """Rebuilds a trained network from an uncompressed array archive."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if any(
                item.compress_type != zipfile.ZIP_STORED for item in entries
            ):
                raise ValueError("Expected uncompressed arrays")
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(arrays["metadata"].item())
            recipe = factory(**meta["recipe"])
            schema, cutoff = metadata(meta, version)
            known = schema.known
            network = backend.restore(
                recipe, len(known), arrays, layout(schema), categories(schema)
            )
    except (
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
        zipfile.BadZipFile,
    ) as error:
        raise ValueError("Invalid neural checkpoint") from error
    return recipe, network, schema, cutoff
