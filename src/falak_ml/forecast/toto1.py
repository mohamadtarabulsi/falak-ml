# SPDX-License-Identifier: SUL-1.0
"""Evaluates original Datadog Toto 1 checkpoints with PyTorch operations."""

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
from falak_ml.forecast import _regression_features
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


@dataclasses.dataclass(frozen=True)
class _Mixture:
    """Holds per-timestep Student's t mixtures in original units."""

    weights: Any
    locations: Any
    scales: Any
    degrees: Any

    def mean(self) -> Any:
        return (self.weights * self.locations).sum(dim=-1)

    def sample(self, rng: np.random.Generator, count: int) -> Any:
        """Draws independent components and innovations per series and lead."""
        cumulative = self.weights.double().cpu().numpy().cumsum(axis=-1)
        shape = (count, *cumulative.shape[1:-1])
        uniforms = rng.random(shape)[..., None] * cumulative[..., -1:]
        component = (uniforms >= cumulative).sum(axis=-1, keepdims=True)

        def choose(values: Any) -> np.ndarray:
            return np.take_along_axis(values.cpu().numpy(), component, -1)[
                ..., 0
            ]

        draws = rng.standard_t(choose(self.degrees))
        values = choose(self.locations) + choose(self.scales) * draws
        return self.locations.new_tensor(values)


@dataclasses.dataclass(frozen=True)
class _Network:
    """Implements full-context decoding without relying on a token cache."""

    torch: Any
    config: dict[str, Any]
    weights: dict[str, Any]

    def _linear(self, name: str, x: Any) -> Any:
        return self.torch.nn.functional.linear(
            x, self.weights[name + ".weight"], self.weights[name + ".bias"]
        )

    def _position(self, query: Any, key: Any) -> tuple[Any, Any]:
        """Rotates adjacent channel pairs and applies Toto's XPos scales."""
        count, width = query.shape[-2:]
        axes = self.torch.arange(0, width, 2, device=query.device)
        steps = self.torch.arange(count, device=query.device).float()[:, None]
        phase = steps * (10000.0 ** (axes / width)).reciprocal()
        angles = phase.repeat_interleave(2, dim=-1)
        rates = (axes + 0.4 * width) / (1.4 * width)
        exponents = (steps - (count - 1) // 2) / 512
        gains = (rates**exponents).repeat(1, 2)

        def rotate(values: Any) -> Any:
            even, odd = values[..., ::2], values[..., 1::2]
            cross = self.torch.stack((-odd, even), dim=-1).flatten(-2)
            return values * angles.cos() + cross * angles.sin()

        return rotate(query) * gains, rotate(key) * gains.reciprocal()

    def _block(self, x: Any, index: int) -> Any:
        """Attends over temporal patches or jointly across series."""
        ops = self.torch.nn.functional
        name = f"model.transformer.layers.{index}."
        heads = self.config["num_heads"]
        temporal = (index + 1) % self.config["spacewise_every_n_layers"] != 0
        if not temporal:
            x = x.transpose(1, 2)
        shape = x.shape
        x = x.reshape(-1, *shape[-2:])

        def normalize(values: Any, layer: int) -> Any:
            rms = (values.square().mean(-1, keepdim=True) + 1e-8).sqrt()
            return values / rms * self.weights[f"{name}norm{layer}.scale"]

        packed = self._linear(name + "attention.wQKV", normalize(x, 1))
        query, key, value = (
            packed.unflatten(-1, (3, -1, heads))
            .transpose(1, 4)
            .transpose(3, 4)
            .unbind(2)
        )
        if temporal:
            query, key = self._position(query, key)
        out = ops.scaled_dot_product_attention(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            is_causal=temporal,
        )
        x = x + self._linear(
            name + "attention.wO", out.transpose(1, 2).flatten(2)
        )
        gate, features = self._linear(
            name + "mlp.0.w12", normalize(x, 2)
        ).chunk(2, -1)
        x = x + self._linear(name + "mlp.0.w3", ops.silu(gate) * features)
        result = x.reshape(shape)
        return result if temporal else result.transpose(1, 2)

    def _scale(self, values: Any, prefix: int) -> tuple[Any, Any, Any]:
        """Normalizes each patch using observations through that patch."""
        patch = self.config["patch_size"]
        data = values.double()
        count = self.torch.arange(1, data.size(-1) + 1, device=values.device)
        means = data.cumsum(-1) / count
        errors = data - means
        increments = errors[..., 1:] * (data[..., 1:] - means[..., :-1])
        totals = self.torch.nn.functional.pad(increments.cumsum(-1), (1, 0))
        scales = (totals / (count - 1).clamp_min(1) + 0.1).sqrt()
        base = (
            data[..., :prefix].var(-1, correction=0, keepdim=True) + 0.1
        ).sqrt()
        scales = scales.clamp((base * 1e-10).clamp_min(0.1), base * 1e10)
        padding = -data.size(-1) % patch
        bias = means[..., patch - padding - 1 :: patch, None].float()
        unit = scales[..., patch - padding - 1 :: patch, None].float()
        padded = self.torch.nn.functional.pad(values, (padding, 0))
        return (
            (padded.unflatten(-1, (-1, patch)) - bias) / unit,
            bias[..., -1:, :],
            unit[..., -1:, :],
        )

    def predict(self, values: Any, prefix: int) -> _Mixture:
        """Decodes the distribution for the patch following the history."""
        patches, bias, unit = self._scale(values, prefix)
        state = self._linear("model.patch_embed.projection", patches)
        for index in range(self.config["num_layers"]):
            state = self._block(state, index)
        decoded = self._linear("model.unembed", state[..., -1, :])
        decoded = decoded.unflatten(
            -1, (self.config["patch_size"], self.config["embed_dim"])
        )

        def head(layer: str) -> Any:
            output = self._linear("model.output_distribution." + layer, decoded)
            if (
                output.shape[-1]
                != self.config["output_distribution_kwargs"]["k_components"]
            ):
                raise ValueError("Unexpected Toto 1 mixture size.")
            return output

        def positive(layer: str) -> Any:
            return self.torch.nn.functional.softplus(head(layer)).clamp_min(
                self.torch.finfo(decoded.dtype).eps
            )

        return _Mixture(
            head("mixture_weights").softmax(-1),
            bias + unit * head("loc_proj"),
            unit * positive("scale_proj"),
            2.0 + positive("df"),
        )


def _load(
    checkpoint: str | pathlib.Path, revision: str | None, device: str
) -> _Network:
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
    return _Network(torch, config, tensors)


def _paths(
    model: _Network,
    history: Any,
    horizon: int,
    samples: int,
    seed: int,
) -> np.ndarray:
    """Feeds predicted patches back as history until the horizon is covered."""
    prefix = history.size(-1)
    initial = model.predict(history, prefix)
    rng = np.random.default_rng(seed)
    paths = []
    remaining = max(1, samples)
    while remaining:
        count = min(16, remaining)
        values = history.expand(count, -1, -1)
        distribution = initial
        while True:
            patch = (
                distribution.sample(rng, count)
                if samples
                else distribution.mean()
            )
            values = model.torch.cat((values, patch), dim=-1)
            if values.size(-1) >= prefix + horizon:
                break
            distribution = model.predict(values, prefix)
        paths.append(values[..., prefix : prefix + horizon].cpu().numpy())
        remaining -= count
    return np.concatenate(paths)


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
        model: _Network,
        panel: _regression_features.Panel,
        levels: np.ndarray,
    ) -> np.ndarray:
        """Keeps independent forecasts invariant to unrelated panel series."""
        if panel.known.shape[-1]:
            raise ValueError("Toto 1 does not use known covariates.")
        inputs = model.torch.tensor(
            panel.targets, dtype=model.torch.float32, device=device
        ).unsqueeze(0)
        groups = [inputs] if joint else inputs.split(1, dim=1)
        try:
            with model.torch.inference_mode():
                values = np.concatenate(
                    [
                        _paths(model, group, panel.horizon, samples, seed)
                        for group in groups
                    ],
                    axis=1,
                )
        except (KeyError, RuntimeError) as exc:
            raise ValueError("Could not evaluate Toto 1 checkpoint.") from exc
        if samples:
            return np.quantile(values, levels, axis=0).transpose(1, 2, 0)
        return values[0, ..., None]

    return _checkpoint_forecast.predictors(loader, infer, quantiles, device)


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
