# SPDX-License-Identifier: SUL-1.0
"""Records neural attention and selection on the fitted prediction path."""

from __future__ import annotations

import contextlib
import copy
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _neural_panel as pooled


@dataclasses.dataclass(frozen=True, eq=False)
class NeuralReport:
    """Learned weights for one invocation of a fitted neural forecaster.

    Attributes:
        attention: Head-averaged weights from query to key dates. Patch
            models report per-channel patch ranges in the history.
        selection: Temporal fusion's variable weights, empty for other models.
    """

    attention: pd.DataFrame
    selection: pd.DataFrame


def _features(fitted):
    """Names the exact channel layout produced by the pooled input encoder."""
    schema = fitted.fields
    names = [f"known:{key}" for key in schema.known]
    if fitted.recipe.calendar:
        names.extend(
            f"calendar:{unit}_{kind}"
            for kind in ("sin", "cos")
            for unit in ("day", "week", "year")
        )
        names.append("calendar:weekend")
    if schema.past:
        names.extend(f"past:{key}" for key in schema.past)
        names.append("observed_mask")
    names.extend(f"static:{key}" for key in schema.static)
    for key, levels in schema.vocabulary:
        if (
            fitted.recipe.categorical_embedding_sizes
            or fitted.recipe.static_embeddings
        ):
            names.append(f"category:{key}")
        else:
            names.extend(f"category:{key!r}={label!r}" for label in levels)
    if fitted.recipe.quantile_levels:
        names.append("probability")
    return names


def _attention_layer(network, recipe):
    layer = network.network if recipe.likelihood else network
    return layer.core if recipe.use_reversible_instance_norm else layer


def _record(network, predict, recipe, grid):
    """Reads trained weights without replacing the model's prediction path."""
    layer = _attention_layer(network, recipe)
    attention, history, future = [], [], []

    def observe(module, inputs, kwargs, unused_output):
        # Replay only the attention layer. Changing need_weights on the main
        # pass can alter the numerical kernel and later recursive predictions.
        _, weights = module.forward(
            *inputs, **(kwargs | {"need_weights": True})
        )
        attention.append(weights.cpu().numpy())

    def select_past(unused_module, unused_inputs, output):
        history.append(output.cpu().numpy())

    def select_future(unused_module, unused_inputs, output):
        future.append(output.cpu().numpy())

    with contextlib.ExitStack() as stack:
        if recipe.architecture == "tft":
            target = layer.attend
            for stage, hook in (
                (layer.past, select_past),
                (layer.future, select_future),
            ):
                stack.callback(stage.weights.register_forward_hook(hook).remove)
        elif recipe.architecture == "transformer":
            if recipe.custom_decoder is not None:
                raise ValueError(
                    "Attention reports require the built-in decoder"
                )
            target = layer.cross_attention
        else:
            encoder = layer.encode
            target = (encoder.extra[-1] if encoder.extra else encoder).attend
        handle = target.register_forward_hook(observe, with_kwargs=True)
        stack.callback(handle.remove)
        predict(recipe, network, grid)
    return attention, history, future


def _selection(values, dates, stage, label, names, metadata):
    return pd.DataFrame(
        {
            **metadata,
            "stage": stage,
            "ds": dates.repeat(values.shape[1]),
            "feature": np.tile([label, *names], len(dates)),
            "weight": values.ravel(),
        }
    )


def _attention(values, queries, keys, metadata):
    return pd.DataFrame(
        {
            **metadata,
            "query_ds": queries.repeat(len(keys)),
            "key_ds": np.tile(keys, len(queries)),
            "weight": values.ravel(),
        }
    )


def _patches(layer, weights, dates, index, names, metadata):
    """Maps overlapping patch tokens to inclusive dates, excluding padding."""
    starts = np.arange(weights.shape[1]) * layer.stride
    ends = np.minimum(starts + layer.patch - 1, len(dates) - 1)
    channels = ["y", *names]
    for offset, channel in enumerate(channels):
        values = weights[index * len(channels) + offset]
        yield _attention(values, dates[ends], dates[ends], metadata).assign(
            channel=channel,
            query_start=dates[starts].repeat(len(starts)),
            key_start=np.tile(dates[starts], len(starts)),
        )


def _tables(fitted, network, grid, origin, recorded):
    """Associates each recorded invocation with its inference block."""
    weights, history, future = recorded
    recipe = fitted.recipe
    names = _features(fitted)
    encoder = names + (["relative_index"] if recipe.add_relative_index else [])
    decoder = "relative_index" if recipe.add_relative_index else "lead"
    levels = recipe.quantile_levels or (None,)
    keys = grid.keys
    lead_dates = pd.DatetimeIndex(keys["ds"].iloc[: grid.horizon])
    prefix = pd.date_range(
        end=origin if recipe.output_chunk_shift else lead_dates[0],
        periods=recipe.context + 1,
        freq=fitted.freq,
    )
    timeline = prefix[:-1].append(lead_dates)
    ids = np.repeat(keys["unique_id"].to_numpy()[:: grid.horizon], len(levels))
    attention, selection = [], []
    for block, matrix in enumerate(weights):
        start = recipe.roll * block
        past = timeline[start : start + recipe.context]
        ahead = lead_dates[start : start + recipe.block_size]
        for index, key in enumerate(ids):
            info = {"unique_id": key, "origin": origin, "block_start": ahead[0]}
            if recipe.quantile_levels:
                info["condition"] = levels[index % len(levels)]
            if recipe.architecture == "patchtst":
                layer = _attention_layer(network, recipe)
                attention.extend(
                    _patches(layer, matrix, past, index, names, info)
                )
                continue
            dates = past
            if history:
                dates = past.append(ahead)
                selection.append(
                    _selection(
                        history[block][index],
                        past,
                        "encoder",
                        "y",
                        encoder,
                        info,
                    )
                )
                selection.append(
                    _selection(
                        future[block][index],
                        ahead,
                        "decoder",
                        decoder,
                        names,
                        info,
                    )
                )
            attention.append(
                _attention(
                    matrix[index][: recipe.roll],
                    ahead[: recipe.roll],
                    dates,
                    info,
                )
            )
    return attention, selection


def capture(fitted, network, history, horizon, future, predict) -> NeuralReport:
    """Collects all blocks including bridges up to the common origin."""
    recipe = fitted.recipe
    if recipe.architecture not in ("tft", "transformer", "patchtst"):
        raise ValueError("Reports require tft, transformer or patchtst")
    # Keep hooks entirely local, including during concurrent prediction calls.
    traced = copy.deepcopy(network)
    attention, selection = [], []
    for grid, origin in pooled.prediction(fitted, history, horizon, future):
        recorded = _record(traced, predict, recipe, grid)
        weights, scores = _tables(fitted, traced, grid, origin, recorded)
        attention.extend(weights)
        selection.extend(scores)
    return NeuralReport(
        pd.concat(attention, ignore_index=True),
        (
            pd.concat(selection, ignore_index=True)
            if selection
            else pd.DataFrame()
        ),
    )
