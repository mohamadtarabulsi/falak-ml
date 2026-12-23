# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Datadog Toto 1 (toto-ts 0.2.0), Copyright 2025 Datadog, Inc.
# This product includes software developed at Datadog
# (https://www.datadoghq.com/).
# toto/model/rope.py, scaler.py, attention.py, transformer.py, backbone.py
# and distribution.py.
# Changes: plain functions on the checkpoint's tensors, complete histories
# only, no token cache and sampling with NumPy.
"""Evaluates original Datadog Toto 1 checkpoints with PyTorch operations."""

from collections import abc
import functools
import importlib
import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _pretrained_inputs
from falak_ml.forecast import _toto1_network
from falak_ml.forecast import _toto_context
from falak_ml.forecast import _validation

_MODEL = "Datadog/Toto-Open-Base-1.0"
REVISIONS = {_MODEL: "0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5"}


def _check_config(config: dict[str, Any]) -> None:
    """Accepts Base 1.0's non-overlapping, time-first architecture."""
    dimensions = (
        "patch_size",
        "embed_dim",
        "num_heads",
        "num_layers",
        "spacewise_every_n_layers",
        "mlp_hidden_dim",
    )
    if (
        not isinstance(config, dict)
        or any(
            not isinstance(config.get(k), int)
            or isinstance(config[k], bool)
            or not 1 <= config[k] <= 8192
            for k in dimensions
        )
        or config.get("stride") != config["patch_size"]
        or config["embed_dim"] % (2 * config["num_heads"])
        or config["embed_dim"] // config["num_heads"] < 4
        or config.get("spacewise_first") is not False
        or config.get("stabilize_with_global") is not True
        or config.get("scale_factor_exponent") != 10.0
        or config.get("scaler_cls")
        != "<class 'model.scaler.CausalPatchStdMeanScaler'>"
        or config.get("output_distribution_classes")
        != ["<class 'model.distribution.MixtureOfStudentTsOutput'>"]
        or not isinstance(config.get("output_distribution_kwargs"), dict)
    ):
        raise ValueError("Expected a Toto 1 Base configuration.")
    _validation.positive(
        config["output_distribution_kwargs"].get("k_components"),
        "k_components",
    )


def _load(
    checkpoint: str | pathlib.Path, revision: str | None, device: str
) -> _toto1_network.Network:
    try:
        torch = importlib.import_module("torch")
        weights = importlib.import_module("safetensors.torch")
    except ImportError as exc:
        raise ImportError("Install falak-ml[toto1].") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select device='cpu'.")
    folder = _checkpoint_forecast.directory(checkpoint, revision)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    _check_config(config)
    tensors = weights.load_file(folder / "model.safetensors", device=device)
    model = _toto1_network.Network(torch, config, tensors)
    patch = config["patch_size"]
    try:
        with torch.inference_mode():
            zeros = torch.zeros((1, 1, patch), device=device)
            model.predict(zeros, patch, _toto1_network.Memory())
    except (KeyError, RuntimeError) as exc:
        raise ValueError("Incompatible Toto 1 weights.") from exc
    return model


def _extended(
    model: _toto1_network.Network,
    history: Any,
    horizon: int,
    distribution: _toto1_network.Mixture,
    memory: _toto1_network.Memory,
    draw: abc.Callable[[_toto1_network.Mixture], Any],
) -> np.ndarray:
    """Feeds predicted patches back as history until the horizon is covered."""
    prefix = history.size(-1)
    values = history
    while True:
        values = model.torch.cat((values, draw(distribution)), dim=-1)
        if values.size(-1) >= prefix + horizon:
            return values[..., prefix : prefix + horizon].cpu().numpy()
        distribution = model.predict(values, prefix, memory)


def _paths(
    model: _toto1_network.Network,
    history: Any,
    horizon: int,
    samples: int,
    seed: int,
) -> np.ndarray:
    """Returns paths by draw, series and lead, or only the path of means.

    Each entry of the batch draws from its own generator, so its numbers
    don't depend on the other entries.
    """
    memory = _toto1_network.Memory()
    initial = model.predict(history, history.size(-1), memory)
    if not samples:
        means = _extended(
            model,
            history,
            horizon,
            initial,
            memory,
            _toto1_network.Mixture.mean,
        )
        return means.reshape(1, -1, horizon)
    entries = []
    for index in range(len(history)):
        rng = np.random.default_rng(seed)
        first = initial.entry(index)
        paths = []
        for start in range(0, samples, 16):
            count = min(16, samples - start)
            draw = functools.partial(
                _toto1_network.Mixture.sample, rng=rng, count=count
            )
            row = history[index].expand(count, -1, -1)
            past = memory.entry(index, history.size(1))
            paths.append(_extended(model, row, horizon, first, past, draw))
        entries.append(np.concatenate(paths))
    return np.concatenate(entries, axis=1)


def _forecast(
    model: _toto1_network.Network,
    targets: Any,
    horizon: int,
    joint: bool,
    samples: int,
    seed: int,
) -> np.ndarray:
    """Runs series of similar length together and restores their order."""
    starts = targets.isnan().sum(dim=1).cpu().numpy()
    if joint and starts.any():
        raise ValueError(
            "joint=True needs series that start on the same date. Drop the "
            "rows before the latest first date or use joint=False."
        )
    patch = model.config["patch_size"]
    starts = _toto_context.starts(starts, targets.size(1), patch)
    batches = _checkpoint_forecast.batches(starts, len(starts) if joint else 16)
    parts = []
    for rows in batches:
        history = targets[rows, starts[rows[0]] :]
        history = history.unsqueeze(0 if joint else 1)
        parts.append(_paths(model, history, horizon, samples, seed))
    order = np.argsort(np.concatenate(batches))
    return np.concatenate(parts, axis=1)[:, order]


def _predictor(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    device: str,
    joint: bool,
    quantiles: abc.Sequence[float],
    samples: int,
    seed: int,
) -> abc.Callable[..., pd.DataFrame]:
    if not isinstance(joint, bool):
        raise ValueError("Expected a boolean for joint.")
    source = _checkpoint_forecast.source(checkpoint, revision, REVISIONS)
    loader = functools.partial(_load, *source, device)

    def infer(
        model: _toto1_network.Network,
        panel: _pretrained_inputs.Inputs,
        levels: np.ndarray,
    ) -> np.ndarray:
        """Keeps independent forecasts invariant to unrelated panel series."""
        if panel.known.shape[-1]:
            raise ValueError("Toto 1 does not use known covariates.")
        targets = model.torch.tensor(
            panel.targets, dtype=model.torch.float32, device=device
        )
        with model.torch.inference_mode():
            values = _forecast(
                model, targets, panel.horizon, joint, samples, seed
            )
        if samples:
            return np.quantile(values, levels, axis=0).transpose(1, 2, 0)
        return values[0, ..., None]

    return _checkpoint_forecast.predictors(
        loader,
        infer,
        quantiles,
        device,
        # The network adds 0.1 to the variance of each series.
        _pretrained_inputs.Reads(starts=True, least=0.5),
    )


def toto1_model(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    revision: str | None = None,
    device: str = "cpu",
    joint: bool = False,
) -> abc.Callable[..., pd.DataFrame]:
    """Forecasts via recursive mixture means from the original Toto Base.

    Args:
        checkpoint: Official ID or local folder with compatible weights.
        revision: Optional full revision for the official model.
        device: Either cpu or cuda.
        joint: Attend across series in the same panel.
    """
    return _checkpoint_forecast.point(
        _predictor(checkpoint, revision, device, joint, [0.5], 0, 0)
    )


def toto1_quantiles(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    num_samples: int = 100,
    seed: int = 0,
    revision: str | None = None,
    device: str = "cpu",
    joint: bool = False,
) -> abc.Callable[..., pd.DataFrame]:
    """Estimates marginal quantiles by sampling autoregressive Toto paths.

    Args:
        checkpoint: Official ID or local folder with compatible weights.
        quantiles: Distinct probabilities strictly between zero and one.
        num_samples: Number of paths to draw per series, at least two.
        seed: Nonnegative integer seed for a local random generator.
        revision: Optional full revision for the official model.
        device: Either cpu or cuda.
        joint: Attend across series in the same panel.
    """
    samples = _validation.positive(num_samples, "num_samples")
    if samples < 2:
        raise ValueError("Use at least two paths for num_samples.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed.")
    return _predictor(
        checkpoint, revision, device, joint, quantiles, samples, seed
    )
