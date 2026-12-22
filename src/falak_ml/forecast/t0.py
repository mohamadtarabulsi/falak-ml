# SPDX-License-Identifier: SUL-1.0
"""Runs The Forecasting Company's T0 models on aligned panels."""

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

_MODEL = "theforecastingcompany/t0-gamma"
REVISIONS = {
    _MODEL: "fef67abad3eed4f227c7b536a6e8ee4e9ab1080d",
    "theforecastingcompany/t0-beta": (
        "941e522547ec63f0f2aad57089fa0f5b8498bdf8"
    ),
    "theforecastingcompany/t0-alpha": (
        "741927847fe02367624749bb9290b2f09f128e7d"
    ),
}


def _load(
    checkpoint: str | pathlib.Path, revision: str | None, device: str
) -> Any:
    """Builds the installed architecture and requires an exact weight match."""
    try:
        torch = importlib.import_module("torch")
        provider = importlib.import_module("t0.torch")
        tensors = importlib.import_module("safetensors.torch")
    except ImportError as error:
        raise ImportError("Install falak-ml[t0] to run T0.") from error
    folder = _checkpoint_forecast.directory(checkpoint, revision)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with torch.random.fork_rng(devices=[]):
        model = provider.T0Forecaster(**config)
    weights = tensors.load_file(folder / "model.safetensors")
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def _infer(
    model: Any,
    panel: _pretrained_inputs.Inputs,
    levels: np.ndarray,
    *,
    batch_size: int,
    joint: bool,
) -> np.ndarray:
    """Keeps each series' features with its own query by default."""
    count = len(panel.targets)
    size = count if joint else 1
    past, known = panel.queries(size)
    # T0 reads past inputs as further targets. Their forecasts are dropped.
    targets = panel.targets.reshape(count // size, size, -1)
    targets = np.concatenate((targets, past), axis=1)
    results = []
    for start in range(0, len(targets), batch_size):
        batch = slice(start, start + batch_size)
        forecast = model.predict(
            targets[batch],
            horizon=panel.horizon,
            quantile_levels=sorted(levels.tolist()),
            future_covariates=known[batch] if known.shape[1] else None,
            # Without it, the empty dates before a start count as missing.
            trim_leading_missing=True,
        )
        results.append(forecast.quantiles[:, :size].cpu().numpy())
    values = np.concatenate(results).reshape((count, panel.horizon, -1))
    # T0 requires ascending levels while callers can use any order.
    return values[:, :, np.argsort(np.argsort(levels))]


def t0_quantiles(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    joint: bool = False,
) -> Forecaster:
    """Builds a T0 quantile forecaster with optional future covariates.

    Args:
        checkpoint: T0 Gamma, Beta or Alpha model ID or local directory.
        quantiles: Distinct levels strictly between zero and one.
        revision: Optional full Hub commit overriding the pinned revision.
        device: Either "cpu" or "cuda".
        batch_size: Maximum number of independent queries per call.
        joint: Treat all series and their covariates as one multivariate query.

    Returns:
        A callable taking history, future and keyword freq. It returns one
        row per future key and level in caller order.
    """
    checkpoint, revision = _checkpoint_forecast.source(
        checkpoint, revision, REVISIONS
    )
    if not isinstance(joint, bool):
        raise ValueError("joint must be a boolean.")
    batch_size = _validation.positive(batch_size, "batch_size")
    return _checkpoint_forecast.predictors(
        functools.partial(_load, checkpoint, revision, device),
        functools.partial(_infer, batch_size=batch_size, joint=joint),
        quantiles,
        device,
        # T0 adds a constant to the spread, which drowns smaller units.
        _pretrained_inputs.Reads(starts=True, past=True, least=0.3),
    )


def t0_model(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    joint: bool = False,
) -> Forecaster:
    """Uses the t0_quantiles options to forecast the median."""
    return _checkpoint_forecast.point(
        t0_quantiles(
            checkpoint,
            quantiles=(0.5,),
            revision=revision,
            device=device,
            batch_size=batch_size,
            joint=joint,
        )
    )
