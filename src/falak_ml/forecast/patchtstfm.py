# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from IBM Granite TSFM 0.3.12, Copyright contributors to the TSFM
# project. tsfm_public/models/patchtst_fm/modeling_patchtst_fm.py
# (PatchTSTFMModel and PatchTSTFMForPrediction), basic.py (TransformerBlock)
# and normalization.py (RevIN).
# Changes: plain functions on the checkpoint's tensors, for complete histories
# and the layout of the R1 checkpoint only. Forecasts of long histories are
# averaged with forecasts of their latest rows, and jumps are removed first.
"""Runs IBM Granite PatchTST-FM R1 checkpoints with PyTorch operations."""

from collections import abc
import dataclasses
import functools
import importlib
import json
import math
import pathlib
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _level_jumps
from falak_ml.forecast import _pretrained_inputs
from falak_ml.forecast import _validation

_MODEL = "ibm-granite/granite-timeseries-patchtst-fm-r1"
REVISIONS = {_MODEL: "151f9c6d576281b95c2ff784d0863bd3f12c80f1"}
# Empty patches after the latest rows of a history, also for a short horizon.
_NEAR = 3


def _check_config(config: dict[str, Any]) -> None:
    """Accepts the noncausal, nonoverlapping R1 architecture."""
    defaults = {
        "block_type": "transformer",
        "mlp_type": "mlp",
        "norm_first": True,
        "prehead_norm": False,
        "qkv_bias": True,
        "is_causal": False,
        "patch_stride": None,
        "randomize_cpm": False,
    }
    dimensions = (
        "context_length",
        "n_patch",
        "d_patch",
        "d_model",
        "n_head",
        "n_layer",
        "pretrain_mask_cont",
        "num_quantile",
    )
    if (
        not isinstance(config, dict)
        or config.get("model_type") != "patchtst_fm"
        or any(config.get(k, v) != v for k, v in defaults.items())
        or any(
            not isinstance(config.get(k), int)
            or isinstance(config[k], bool)
            or not 1 <= config[k] <= 8192
            for k in dimensions
        )
        or config["n_patch"] * config["d_patch"] != config["context_length"]
        or config["d_model"] % config["n_head"]
    ):
        raise ValueError("Expected a PatchTST-FM R1 configuration.")
    grid = _validation.levels(config.get("quantile_levels"))
    if (
        grid is None
        or len(grid) != config["num_quantile"]
        or not np.all(np.diff(grid) > 0)
    ):
        raise ValueError("Expected ordered PatchTST-FM quantile levels.")


@dataclasses.dataclass(frozen=True)
class _Transformer:
    """Evaluates the fixed R1 architecture without importing model code."""

    torch: Any
    config: dict[str, Any]
    weights: dict[str, Any]

    def _parameters(self, name: str) -> tuple[Any, Any]:
        prefix = "backbone." + name
        return self.weights[prefix + ".weight"], self.weights[prefix + ".bias"]

    def _linear(self, name: str, x: Any) -> Any:
        return self.torch.nn.functional.linear(x, *self._parameters(name))

    def _project(self, name: str, x: Any) -> Any:
        mid = self.torch.sigmoid(self._linear(name + ".layer1", x))
        return self._linear(name + ".layer2", mid) + self._linear(
            name + ".residual", x
        )

    def _block(self, x: Any, mask: Any, index: int) -> Any:
        """Attends over retained patches and updates their representations."""
        prefix = f"blocks.{index}."
        batch, count, width = x.shape
        heads = self.config["n_head"]
        ops = self.torch.nn.functional

        def norm(layer: str, values: Any) -> Any:
            return ops.layer_norm(
                values, (width,), *self._parameters(prefix + layer), eps=1e-6
            )

        qkv = self._linear(prefix + "attn.qkv", norm("norm1", x))
        qkv = qkv.reshape(batch, count, 3, heads, width // heads)
        attended = ops.scaled_dot_product_attention(
            *qkv.permute(2, 0, 3, 1, 4), attn_mask=mask
        )
        x = x + self._linear(
            prefix + "attn.proj", attended.transpose(1, 2).reshape(x.shape)
        )
        mid = self._linear(prefix + "mlp.layers.0", norm("norm2", x))
        return x + self._linear(
            prefix + "mlp.layers.4", ops.gelu(mid, approximate="tanh")
        )

    def _encode(self, data: Any, slots: int) -> Any:
        """Prunes full padding patches and aligns positions to the right."""
        patch = self.config["d_patch"]
        left = (-(data.size(1) + slots)) % patch
        inputs = [
            self.torch.nn.functional.pad(t, (left, slots)).unflatten(
                1, (-1, patch)
            )
            for t in (data, self.torch.ones_like(data))
        ]
        x = self._project("in_layer", self.torch.cat(inputs, dim=-1))
        positions = self.weights["backbone.pos_embed.embedding.weight"]
        x = x + positions[-x.size(1) :]
        mask = None
        if left > patch * 0.9:
            keep = self.torch.arange(x.size(1), device=x.device) > 0
            mask = keep[:, None] & keep
        for index in range(self.config["n_layer"]):
            x = self._block(x, mask, index)
        return self._project("out_layer", x)

    def read(self, targets: np.ndarray, horizon: int, slots: int) -> Any:
        """Normalizes retained targets and decodes all trained quantiles."""
        patch = self.config["d_patch"]
        count = self.config["num_quantile"]
        source = self.weights["backbone.pos_embed.embedding.weight"]
        past = self.config["context_length"] - slots
        x = self.torch.as_tensor(
            targets[:, -past:], dtype=source.dtype, device=source.device
        )
        center = x.mean(dim=1, keepdim=True)
        scale = x.std(dim=1, correction=0, keepdim=True)
        scale = scale.masked_fill(scale <= 1e-5, 1)
        raw = self._encode(self.torch.asinh((x - center) / scale), slots)
        raw = raw.unflatten(2, (count + 1, patch)).transpose(2, 3)
        raw = raw.flatten(1, 2)[:, -slots:][:, :horizon]
        increments = self.torch.nn.functional.softplus(raw[..., 1:]) / count
        normalized = raw[..., :1] + increments.cumsum(dim=-1)
        return (
            self.torch.sinh(normalized) * scale[..., None] + center[..., None]
        )

    def run(
        self, targets: np.ndarray, horizon: int, mean: bool, average: bool
    ) -> np.ndarray:
        """Averages the quantiles of one or more readings of each history."""
        patch = self.config["d_patch"]
        slots = max(horizon, patch * max(2, self.config["pretrain_mask_cont"]))
        past = self.config["context_length"] - slots
        if past < 1:
            raise ValueError("The horizon leaves no context for PatchTST-FM.")
        values = self.read(targets, horizon, slots)
        sizes = _recent(min(past, targets.shape[1]), horizon) if average else ()
        # Fewer empty slots suit a short history, but only as whole patches.
        near = patch * max(_NEAR, math.ceil(horizon / patch))
        for rows in sizes:
            values = values + self.read(targets[:, -rows:], horizon, near)
        values = values / (1 + len(sizes))
        if mean:
            grid = values.new_tensor(self.config["quantile_levels"])
            integrated = self.torch.trapz(values, grid, dim=-1)
            tails = values[..., 0] * grid[0] + values[..., -1] * (1 - grid[-1])
            values = (integrated + tails).unsqueeze(-1)
        return values.cpu().numpy()


def _recent(count: int, horizon: int) -> list[int]:
    """Returns how many of the latest rows to read again, if there are more.

    The network scales a history by all its rows. The latest ones alone say
    more about the level and the pattern of today.
    """
    sizes = (max(512, 4 * horizon), max(256, 2 * horizon))
    return [size for size in sizes if size < count]


def _load(
    checkpoint: str | pathlib.Path, revision: str | None, device: str
) -> _Transformer:
    try:
        torch = importlib.import_module("torch")
        weights = importlib.import_module("safetensors.torch")
    except ImportError as exc:
        raise ImportError("Install falak-ml[patchtstfm].") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select device='cpu'.")
    folder = _checkpoint_forecast.directory(checkpoint, revision)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    _check_config(config)
    tensors = weights.load_file(folder / "model.safetensors", device=device)
    model = _Transformer(torch, config, tensors)
    try:
        with torch.inference_mode():
            model.run(np.zeros((1, 1)), 1, False, False)
    except (KeyError, RuntimeError) as exc:
        raise ValueError("Incompatible PatchTST-FM weights.") from exc
    return model


def _same_level(panel: _pretrained_inputs.Inputs) -> np.ndarray:
    """Moves rows before a sudden jump to the level after it.

    The old level would pull the forecast back for months.
    """
    dates = panel.keys["ds"].iloc[: min(2, panel.horizon)]
    first = 1
    if len(dates) == 2 and pd.api.types.is_datetime64_any_dtype(dates):
        first = math.ceil(pd.Timedelta(1, "D") / dates.diff().iloc[1])
    values = panel.targets * panel.scale + panel.center
    moved = _level_jumps.leveled(values, first)
    # Histories without a jump keep every bit.
    return np.where(
        moved == values, panel.targets, (moved - panel.center) / panel.scale
    )


def _infer(
    model: _Transformer,
    panel: _pretrained_inputs.Inputs,
    levels: np.ndarray,
    *,
    batch_size: int,
    mean: bool,
    average: bool,
) -> np.ndarray:
    if panel.known.shape[2]:
        raise ValueError("PatchTST-FM accepts target history only.")
    grid = model.config["quantile_levels"]
    if not mean and any(q not in grid for q in levels):
        raise ValueError(
            f"PatchTST-FM is trained on {len(grid)} quantiles from {grid[0]} "
            f"to {grid[-1]}. Choose only those."
        )
    targets = _same_level(panel) if average else panel.targets
    with model.torch.inference_mode():
        batches = [
            model.run(
                targets[start : start + batch_size],
                panel.horizon,
                mean,
                average,
            )
            for start in range(0, len(targets), batch_size)
        ]
    values = np.concatenate(batches)
    return values if mean else values[..., [grid.index(q) for q in levels]]


def _predictor(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    device: str,
    batch_size: int,
    quantiles: abc.Sequence[float],
    mean: bool,
    average: bool,
) -> Forecaster:
    checkpoint, revision = _checkpoint_forecast.source(
        checkpoint, revision, REVISIONS
    )
    batch_size = _validation.positive(batch_size, "batch_size")
    return _checkpoint_forecast.predictors(
        functools.partial(_load, checkpoint, revision, device),
        functools.partial(
            _infer,
            batch_size=batch_size,
            mean=mean,
            average=_validation.flag(average, "average"),
        ),
        quantiles,
        device,
    )


def patchtstfm_model(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    point: str = "median",
    average: bool = True,
) -> Forecaster:
    """Returns point forecasts of IBM's PatchTST-FM.

    Args:
        checkpoint: Name of IBM's checkpoint or a local folder with it.
        revision: Commit of the checkpoint, if not the tested one.
        device: Either "cpu" or "cuda".
        batch_size: Series to forecast at once.
        point: "median" for the lowest absolute error, or "mean" for the
            lowest squared error, with constant tails of the distribution.
        average: Read the latest 512 and 256 rows of a longer history once
            more on their own and average the forecasts. Rows before a sudden
            jump move to the level after it. False reads each history once
            and unchanged, as IBM's package does, which takes less time.
    """
    if point not in ("median", "mean"):
        raise ValueError("point must be 'median' or 'mean'.")
    options = (checkpoint, revision, device, batch_size, (0.5,))
    return _checkpoint_forecast.point(
        _predictor(*options, point == "mean", average)
    )


def patchtstfm_quantiles(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    average: bool = True,
) -> Forecaster:
    """Returns native quantiles from PatchTST-FM's trained distribution.

    Args:
        checkpoint: Name of IBM's checkpoint or a local folder with it.
        quantiles: Probabilities from 0.01 to 0.99 in steps of 0.01.
        revision: Commit of the checkpoint, if not the tested one.
        device: Either "cpu" or "cuda".
        batch_size: Series to forecast at once.
        average: Average the quantiles with those of the latest 512 and 256
            rows alone, and move rows before a sudden jump to the level after
            it. False reads each history once and unchanged.
    """
    return _predictor(
        checkpoint, revision, device, batch_size, quantiles, False, average
    )
