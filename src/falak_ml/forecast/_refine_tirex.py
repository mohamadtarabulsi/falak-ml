# SPDX-License-Identifier: SUL-1.0
"""Fits original TiRex and restores its full state."""

from collections import abc
import dataclasses
import functools
import importlib
import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _pretrained_inputs
from falak_ml.forecast._refine_heads import Head, relative_pinball
from falak_ml.forecast.tirex import (
    _DIGEST,
    _first,
    _load_first,
    _provider,
)


def _save(model: Any, folder: pathlib.Path) -> None:
    """Persists only constructor metadata and tensors for future fits."""
    options = dataclasses.asdict(model.config)
    options.pop("nan_mask_value")
    config = dict(
        train_ctx_len=options.pop("train_ctx_len"), model_config=options
    )
    (folder / "config.json").write_text(
        json.dumps(config, allow_nan=False), encoding="utf-8"
    )
    tensors = importlib.import_module("safetensors.torch")
    tensors.save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in model.state_dict().items()
        },
        folder / "model.safetensors",
    )


def _restore(folder: pathlib.Path, device: str) -> tuple[Any, Any]:
    """Instantiates the torch backend with the exact saved configuration."""
    torch, provider = _provider("tirex", device)
    options = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = provider.TiRexZero("torch", **options)
    tensors = importlib.import_module("safetensors.torch")
    model.load_state_dict(
        tensors.load_file(folder / "model.safetensors"), strict=True
    )
    return torch, model.to(device).eval()


def _check_length(model: Any, horizon: int) -> None:
    """Rejects rollouts where synthetic mask patches erase the last value."""
    size = model.config.output_patch_size
    if (horizon - 1) // size * size >= model.config.train_ctx_len:
        raise ValueError("TiRex horizon leaves no observed context.")


def _loss(model: Any, x: Any, y: Any) -> Any:
    """Differentiates the provider's native masked multi-patch rollout."""
    _check_length(model, y.shape[1])
    forecast = getattr(model, "_forecast_tensor")
    tensor = forecast(x, prediction_length=y.shape[1])
    return relative_pinball(
        x, tensor.transpose(1, 2), y, y.new_tensor(model.config.quantiles)
    )


def load(
    folder: pathlib.Path,
    device: str,
    sha256: str | None,
    *,
    resuming: bool,
    full: bool = False,
) -> Head:
    """Authenticates a local original checkpoint or resumes a guarded fit."""
    if resuming:
        if sha256 is not None:
            raise ValueError("Omit sha256 when continuing a fitted TiRex.")
        torch, model = _restore(folder, device)
    else:
        torch, model = _load_first(
            folder, None, device, _DIGEST if sha256 is None else sha256
        )
    model.requires_grad_(full)
    model.output_patch_embedding.requires_grad_(True)
    return Head(
        torch,
        model.state_dict(keep_vars=True),
        functools.partial(_loss, model),
        export=functools.partial(_save, model),
        module=model,
    )


def _infer(
    loaded: tuple[Any, Any],
    panel: _pretrained_inputs.Inputs,
    levels: np.ndarray,
) -> np.ndarray:
    """Applies the training context guard to longer inference requests."""
    _check_length(loaded[1], panel.horizon)
    return _first(loaded, panel, levels, batch_size=32)


def distribution(
    path: pathlib.Path, *, device: str, quantiles: abc.Sequence[float]
) -> abc.Callable[..., pd.DataFrame]:
    """Restores the requested quantile columns in future row order."""
    return _checkpoint_forecast.predictors(
        functools.partial(_restore, path, device),
        _infer,
        quantiles,
        device,
        _pretrained_inputs.Reads(starts=True),
    )


def point(
    path: pathlib.Path, *, device: str
) -> abc.Callable[..., pd.DataFrame]:
    """Returns TiRex medians from the fitted head."""
    return _checkpoint_forecast.point(
        distribution(path, device=device, quantiles=(0.5,))
    )
