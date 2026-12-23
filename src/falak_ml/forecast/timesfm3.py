# SPDX-License-Identifier: SUL-1.0
"""Forecasts aligned panels with Google's TimesFM 3.0 PyTorch API."""

from collections import abc
import functools
import importlib
import json
import pathlib
from typing import Any

import numpy as np

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _pretrained_inputs
from falak_ml.forecast import _validation

_MODEL = "google/timesfm-3.0-pytorch"
_PINNED = {_MODEL: "297aa8f81ab7e152fa70c00de64e2da596d50572"}


def _load(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    device: str,
    batch_size: int,
) -> Any:
    """Loads the provider's native architecture from local safetensors."""
    try:
        torch = importlib.import_module("torch")
        provider = importlib.import_module("timesfm3")
        tensors = importlib.import_module("safetensors")
    except ImportError as exc:
        raise ImportError("Install falak-ml[timesfm3] for TimesFM 3.") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select device='cpu'.")
    folder = _checkpoint_forecast.directory(checkpoint, revision)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    required = {"transformer_config", "residual_block_config", "quantiles"}
    if (
        not isinstance(config, dict)
        or not required.issubset(config)
        or "auto_map" in config
        or (folder / "pytorch_model.bin").exists()
    ):
        raise ValueError("Expected a plain TimesFM 3 safetensors checkpoint.")
    grid = _validation.levels(config["quantiles"])
    if grid is None or 0.5 not in grid or not np.all(np.diff(grid) > 0):
        raise ValueError("Expected ordered trained quantiles including 0.5.")
    model = provider.TimesFM3Forecaster.from_pretrained(
        str(folder),
        device=device,
        local_files_only=True,
        per_core_batch_size=batch_size,
        median_quantile_index=list(grid).index(0.5),
    )
    # The provider's loader permits missing parameters. Reject any discrepancy
    # before a randomly initialized layer can influence the forecast.
    with tensors.safe_open(
        folder / "model.safetensors", framework="pt"
    ) as weights:
        if set(weights.keys()) != set(model.model.state_dict()):
            raise ValueError(
                "Weights do not match the TimesFM 3 configuration."
            )
    return model


def _infer(
    model: Any,
    panel: _pretrained_inputs.Inputs,
    levels: np.ndarray,
    *,
    joint: bool,
) -> np.ndarray:
    """Passes released targets, past inputs and known covariates."""
    grid = list(model.config.quantiles)
    if any(level not in grid for level in levels):
        raise ValueError(f"Choose quantiles from the checkpoint grid {grid}.")
    columns = [grid.index(level) for level in levels]
    count = len(panel.targets)
    size = count if joint else 1
    past, known = panel.queries(size)
    variates = size + past.shape[1] + known.shape[1]
    limit = model.config.transformer_config.transformer.max_variates
    if variates > limit:
        raise ValueError(
            f"TimesFM 3 supports at most {limit} variates per query."
        )
    contexts = [panel.targets] if joint else list(panel.targets)
    batch = model.predict_batch(
        contexts=contexts,
        horizon=panel.horizon,
        past_only_covariates=list(past) if past.size else None,
        past_future_covariates=list(known) if known.size else None,
        return_quantiles=True,
        sort_quantiles=True,
    )
    forecasts = [result.quantiles for result in batch]
    expected = (count, panel.horizon, len(grid))
    values = np.asarray(forecasts)
    if joint:
        values = values[0]
    if values.shape != expected:
        raise ValueError("Unexpected TimesFM 3 forecast shape.")
    return values[:, :, columns]


def timesfm3_quantiles(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    acknowledge_license: bool = False,
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 4,
    joint: bool = False,
) -> Forecaster:
    """Builds a TimesFM 3 forecaster for ordered quantile levels.

    Args:
        checkpoint: Official Google model ID or a trusted local directory.
        quantiles: Distinct levels from the checkpoint's own grid.
        acknowledge_license: Set True for eligible use of Google's restricted
            checkpoint after reviewing its noncommercial license.
        revision: Optional full Hub commit overriding the pinned revision.
        device: Either "cpu" or "cuda".
        batch_size: Queries to process together.
        joint: Treat all series and their known covariates as one query.

    Returns:
        A callable taking history, future and keyword freq. It emits one row
        per future key and level in input order.
    """
    checkpoint, revision = _checkpoint_forecast.source(
        checkpoint, revision, _PINNED
    )
    if acknowledge_license is not True:
        raise ValueError(
            "Review the TimesFM noncommercial license at "
            "https://huggingface.co/google/timesfm-3.0-pytorch and set "
            "acknowledge_license=True only for eligible use. The license "
            "also covers a local copy of the weights."
        )
    if not isinstance(joint, bool):
        raise ValueError("joint must be a boolean.")
    batch_size = _validation.positive(batch_size, "batch_size")
    return _checkpoint_forecast.predictors(
        functools.partial(_load, checkpoint, revision, device, batch_size),
        functools.partial(_infer, joint=joint),
        quantiles,
        device,
        # Padding a shorter history changes its independent forecast.
        _pretrained_inputs.Reads(starts=joint, past=True),
    )


def timesfm3_model(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    acknowledge_license: bool = False,
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 4,
    joint: bool = False,
) -> Forecaster:
    """Uses the timesfm3_quantiles options to forecast the median."""
    return _checkpoint_forecast.point(
        timesfm3_quantiles(
            checkpoint,
            quantiles=(0.5,),
            acknowledge_license=acknowledge_license,
            revision=revision,
            device=device,
            batch_size=batch_size,
            joint=joint,
        )
    )
