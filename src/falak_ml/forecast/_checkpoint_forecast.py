# SPDX-License-Identifier: SUL-1.0
"""Validates checkpoint sources and restores forecast rows to input order."""

from collections import abc
import importlib
import pathlib
import re
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _observed
from falak_ml.forecast import _pretrained_inputs
from falak_ml.forecast import _pretrained_weights
from falak_ml.forecast import _shared
from falak_ml.forecast import _validation

_ROW_ATTRIBUTES = ("forecast_releases", "forecast_known_at", "forecast_filled")


def source(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    pinned: dict[str, str],
) -> tuple[str | pathlib.Path, str | None]:
    """Accepts an explicit local directory or a pinned provider repository."""
    if isinstance(checkpoint, pathlib.Path):
        if revision is not None:
            raise ValueError("A local checkpoint cannot take a revision.")
        return checkpoint.resolve(), None
    if not isinstance(checkpoint, str) or checkpoint not in pinned:
        raise ValueError(f"Expected one of {list(pinned)} or a pathlib.Path.")
    if revision is None:
        revision = pinned[checkpoint]
    if not isinstance(revision, str) or not re.fullmatch(
        "[a-f0-9]{40}", revision
    ):
        raise ValueError("Expected a 40-character lowercase commit revision.")
    return checkpoint, revision


def directory(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    files: tuple[str, ...] = ("config.json", "model.safetensors"),
) -> pathlib.Path:
    """Fetches only the named metadata and weights from a pinned revision."""
    if isinstance(checkpoint, pathlib.Path):
        folder = checkpoint
    else:
        hub = importlib.import_module("huggingface_hub")
        folder = pathlib.Path(
            hub.snapshot_download(
                repo_id=checkpoint,
                revision=revision,
                allow_patterns=list(files),
                token=False,
            )
        )
    if not all((folder / name).is_file() for name in files):
        required = ", ".join(files)
        raise ValueError(f"Checkpoint requires {required}.")
    return folder


def by_length(
    model: abc.Callable[..., pd.DataFrame],
    history: pd.DataFrame,
    future: pd.DataFrame,
    freq: str,
) -> pd.DataFrame:
    """Calls a model for aligned panels once per history length."""
    lengths = history["unique_id"].value_counts()
    if lengths.nunique() < 2:
        return model(history, future, freq=freq)
    shares = split(history, future, lengths)
    results = [model(past, grid, freq=freq) for past, grid, _ in shares]
    return joined(results, [rows for *_, rows in shares], future)


def split(
    history: pd.DataFrame, future: pd.DataFrame, labels: pd.Series
) -> list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray]]:
    """Divides two panels by a label per series, given by unique_id.

    Returns:
        For each label the history, the requested rows and the positions of
        these rows in future.
    """
    parts = []
    grids = future.groupby(future["unique_id"].map(labels)).indices
    for label, rows in history.groupby(
        history["unique_id"].map(labels)
    ).indices.items():
        past = history.iloc[rows].reset_index(drop=True)
        past.attrs = {
            key: _shared.take(history.attrs[key], rows)
            for key in _ROW_ATTRIBUTES
            if key in history.attrs
        }
        if "forecast_inputs" in history.attrs:
            past.attrs["forecast_inputs"] = _observed.select(
                history.attrs["forecast_inputs"], rows
            )
        parts.append((past, future.iloc[grids[label]], grids[label]))
    return parts


def joined(
    results: list[pd.DataFrame],
    positions: list[np.ndarray],
    future: pd.DataFrame,
) -> pd.DataFrame:
    """Puts the forecasts of all shares into the order of future."""
    places = [
        np.repeat(rows, len(result) // len(rows))
        for result, rows in zip(results, positions, strict=True)
    ]
    order = np.argsort(np.concatenate(places), kind="stable")
    result = pd.concat(results, ignore_index=True).iloc[order]
    if "quantile" in result:
        return result.reset_index(drop=True)
    return result.set_axis(future.index)


def batches(starts: np.ndarray, size: int) -> list[np.ndarray]:
    """Groups the positions of series that start at similar steps.

    A batch is as long as its longest series, so this saves padding.
    """
    order = np.argsort(starts, kind="stable")
    return np.split(order, range(size, len(order), size))


def predictors(
    loader: abc.Callable[[], Any],
    infer: abc.Callable[
        [Any, _pretrained_inputs.Inputs, np.ndarray], np.ndarray
    ],
    quantiles: abc.Sequence[float],
    device: str,
    reads: _pretrained_inputs.Reads = _pretrained_inputs.Reads(),
) -> abc.Callable[..., pd.DataFrame]:
    """Caches inference weights and maps panel predictions to keys.

    Args:
        loader: Loads the network on its first use.
        infer: Forecasts each series, lead and level from readable inputs.
        quantiles: Requested probabilities in output order.
        device: Either "cpu" or "cuda".
        reads: What the network accepts. Without reads.starts it runs once
            per history length.
    """
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Quantiles are required.")
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise ValueError("Expected device 'cpu' or 'cuda'.")
    load = _pretrained_weights.Weights(loader)

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Produces the requested quantiles per key, including bridge dates."""
        panel = _pretrained_inputs.read(history, future, freq, reads)
        values = panel.restore(infer(load(), panel, levels))
        expected = (len(panel.targets), panel.horizon, len(levels))
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(
                "Invalid forecast shape or non-finite predictions."
            )
        ordered = values.reshape(len(future), -1)[np.argsort(panel.keys.index)]
        rows = np.repeat(np.arange(len(future)), len(levels))
        result = future[["unique_id", "ds"]].iloc[rows].reset_index(drop=True)
        result["quantile"] = np.tile(levels, len(future))
        result["prediction"] = ordered.ravel()
        return result

    @_observed.reader
    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Runs series of different lengths apart if the network needs it."""
        if reads.starts:
            return forecast(history, future, freq=freq)
        return by_length(forecast, history, future, freq)

    return predict


def point(
    median: abc.Callable[..., pd.DataFrame],
) -> abc.Callable[..., pd.DataFrame]:
    """Converts a median-only provider to the point forecast interface."""

    @_observed.reader
    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Preserves the index and ordering of the requested keys."""
        return (
            median(history, future, freq=freq)
            .drop(columns="quantile")
            .set_axis(future.index)
        )

    return predict
