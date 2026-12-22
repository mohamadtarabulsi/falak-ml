# SPDX-License-Identifier: SUL-1.0
"""Implements the network of the original Toto Base with PyTorch operations."""

import dataclasses
from typing import Any

import numpy as np


@dataclasses.dataclass(frozen=True)
class Mixture:
    """Holds per-timestep Student's t mixtures in original units."""

    weights: Any
    locations: Any
    scales: Any
    degrees: Any

    def entry(self, index: int) -> "Mixture":
        """Selects one entry of the batch."""
        fields = (self.weights, self.locations, self.scales, self.degrees)
        return Mixture(*(field[index : index + 1] for field in fields))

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
class _Reading:
    """Holds what every temporal layer needs to know about its patches.

    Attributes:
        cosines: Rotation of each patch and channel.
        sines: Rotation of each patch and channel.
        gains: XPos scale of each patch and channel.
        mask: Patches that each patch sees, or None for all earlier ones.
    """

    cosines: Any
    sines: Any
    gains: Any
    mask: Any | None


@dataclasses.dataclass(frozen=True)
class Network:
    """Implements full-context decoding without relying on a token cache."""

    torch: Any
    config: dict[str, Any]
    weights: dict[str, Any]

    def _linear(self, name: str, x: Any) -> Any:
        return self.torch.nn.functional.linear(
            x, self.weights[name + ".weight"], self.weights[name + ".bias"]
        )

    def _reading(self, seen: Any) -> _Reading:
        """Places each patch after the first one with a value of its series.

        Toto's rotation isn't invariant to a shift of all positions.
        """
        patch = self.config["patch_size"]
        padded = self.torch.nn.functional.pad(seen, (-seen.size(-1) % patch, 0))
        filled = padded.unflatten(-1, (-1, patch)).any(-1).flatten(0, 1)
        count = filled.size(-1)
        width = self.config["embed_dim"] // self.config["num_heads"]
        axes = self.torch.arange(0, width, 2, device=seen.device)
        steps = (filled.cumsum(-1) - 1).clamp_min(0).float()[:, None, :, None]
        phase = steps * (10000.0 ** (axes / width)).reciprocal()
        angles = phase.repeat_interleave(2, dim=-1)
        rates = (axes + 0.4 * width) / (1.4 * width)
        exponents = (steps - (count - 1) // 2) / 512
        gains = (rates**exponents).repeat(1, 1, 1, 2)
        mask = None
        if not filled.all():
            past = self.torch.ones(
                (count, count), dtype=self.torch.bool, device=seen.device
            ).tril()
            # A patch before the first value sees only itself, since
            # attention to nothing returns NaN.
            mask = (filled[:, None] & past | past & past.T)[:, None]
        return _Reading(angles.cos(), angles.sin(), gains, mask)

    def _attend(
        self, query: Any, key: Any, value: Any, reading: _Reading
    ) -> Any:
        """Lets each patch of a series see its earlier patches."""

        def rotate(values: Any) -> Any:
            even, odd = values[..., ::2], values[..., 1::2]
            cross = self.torch.stack((-odd, even), dim=-1).flatten(-2)
            return values * reading.cosines + cross * reading.sines

        return self.torch.nn.functional.scaled_dot_product_attention(
            rotate(query) * reading.gains,
            rotate(key) * reading.gains.reciprocal(),
            value.contiguous(),
            attn_mask=reading.mask,
            is_causal=reading.mask is None,
        )

    def _block(self, x: Any, index: int, reading: _Reading) -> Any:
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
            out = self._attend(query, key, value, reading)
        else:
            out = ops.scaled_dot_product_attention(
                query.contiguous(), key.contiguous(), value.contiguous()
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

    def _scale(
        self, values: Any, seen: Any, prefix: int
    ) -> tuple[Any, Any, Any]:
        """Normalizes each patch using observations through that patch."""
        patch = self.config["patch_size"]
        data = values.double()
        count = seen.cumsum(-1).clamp_min(1)
        means = data.cumsum(-1) / count
        errors = data - means
        increments = errors[..., 1:] * (data[..., 1:] - means[..., :-1])
        totals = self.torch.nn.functional.pad(increments.cumsum(-1), (1, 0))
        scales = (totals / (count - 1).clamp_min(1) + 0.1).sqrt()
        last = slice(prefix - 1, prefix)
        base = (totals[..., last] / count[..., last] + 0.1).sqrt()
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

    def predict(self, values: Any, prefix: int) -> Mixture:
        """Decodes the distribution for the patch following the history.

        Args:
            values: Targets by batch entry, series and step. NaN marks the
                steps before a series starts.
            prefix: Number of steps in the original history.
        """
        seen = ~values.isnan()
        values = self.torch.where(seen, values, 0.0)
        reading = self._reading(seen)
        patches, bias, unit = self._scale(values, seen, prefix)
        state = self._linear("model.patch_embed.projection", patches)
        for index in range(self.config["num_layers"]):
            state = self._block(state, index, reading)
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

        return Mixture(
            head("mixture_weights").softmax(-1),
            bias + unit * head("loc_proj"),
            unit * positive("scale_proj"),
            2.0 + positive("df"),
        )
