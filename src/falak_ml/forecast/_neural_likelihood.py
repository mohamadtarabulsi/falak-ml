# SPDX-License-Identifier: SUL-1.0
"""Conditional probability laws for direct and autoregressive decoders."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from falak_ml.forecast import _neural_dropout
from falak_ml.forecast import _neural_laws as laws
from falak_ml.forecast import _neural_windows as windows

if TYPE_CHECKING:
    from falak_ml.forecast.neural import _Neural


def _interpolate(
    values: torch.Tensor, levels: tuple[float, ...], rng: np.random.Generator
) -> torch.Tensor:
    """Inverts a piecewise-linear quantile function with constant tails."""
    grid = np.asarray(levels)
    probabilities = rng.random(values.shape[:-1]).clip(grid[0], grid[-1])
    upper = np.searchsorted(grid, probabilities, side="right").clip(
        1, len(grid) - 1
    )
    fraction = (probabilities - grid[upper - 1]) / (
        grid[upper] - grid[upper - 1]
    )
    result = values.numpy()
    left = np.take_along_axis(result, upper[..., None] - 1, axis=-1)[..., 0]
    right = np.take_along_axis(result, upper[..., None], axis=-1)[..., 0]
    return torch.from_numpy(left * (1 - fraction) + right * fraction)


class Likelihood(nn.Module):
    """Uses the same output law for training, point forecasts and path draws."""

    def __init__(self, recipe: _Neural):
        super().__init__()
        self.family = recipe.likelihood
        self.levels = recipe.quantile_levels
        self.original_units = self.family in windows.ORIGINAL
        widths = {
            "student_t": 3,
            "poisson": 1,
            "geometric": 1,
            "half_normal": 1,
            "exponential": 1,
            "continuous_bernoulli": 1,
            "bernoulli": 1,
            "quantile": len(self.levels or ()),
        }
        self.width = widths.get(self.family, 2)

    def parameters_for(
        self,
        history: torch.Tensor,
        future: torch.Tensor,
        previous: torch.Tensor | None,
    ) -> torch.Tensor:
        """Returns raw parameters for training on a block of targets."""
        raise NotImplementedError

    def _law(self, raw: torch.Tensor, scale: torch.Tensor):
        """Builds conditional distributions on the scale used for training."""
        if self.family in laws.EXTRA:
            return laws.build(self.family, raw, scale)
        if self.family == "bernoulli":
            return torch.distributions.Bernoulli(
                logits=raw[..., 0], validate_args=False
            )
        if self.original_units:
            mean = (functional.softplus(raw[..., 0]) + 1e-6) * scale
            if self.family == "poisson":
                return torch.distributions.Poisson(mean, validate_args=False)
            size = (functional.softplus(raw[..., 1]) + 1e-4).to(mean)
            return torch.distributions.NegativeBinomial(
                size, logits=mean.log() - size.log(), validate_args=False
            )
        if self.family == "quantile":
            return raw.sort(dim=-1).values
        location = raw[..., 0]
        spread = 0.03 + functional.softplus(raw[..., 1])
        if self.family == "student_t":
            degrees = 2.01 + functional.softplus(raw[..., 2])
            return torch.distributions.StudentT(
                degrees, location, spread, validate_args=False
            )
        if self.family == "laplace":
            return torch.distributions.Laplace(
                location, spread, validate_args=False
            )
        return torch.distributions.Normal(location, spread, validate_args=False)

    def loss(
        self, history, future, truth, scale, *, reduce=True
    ) -> torch.Tensor:
        """Scores constrained targets in original units."""
        previous = (truth / scale).float() if self.original_units else truth
        raw = self.parameters_for(history, future, previous)
        law = self._law(raw, scale)
        if self.family == "quantile":
            error = truth.unsqueeze(-1) - law
            levels = error.new_tensor(self.levels)
            values = torch.maximum(error * levels, error * (levels - 1))
        else:
            values = -law.log_prob(truth)
        return values.mean() if reduce else values

    def _value(self, raw, scale, generator, collector=None) -> torch.Tensor:
        """Returns a conditional point or a draw from a private CPU stream."""
        law = self._law(raw, scale)
        if self.family == "quantile":
            if collector is not None:
                collector.append(law)
            if generator is None:
                return law[..., self.levels.index(0.5)]
            return _interpolate(law, self.levels, generator)
        if collector is not None:
            collector.append(laws.parameters(self.family, law))
        if generator is None:
            return law.loc if self.family == "cauchy" else law.mean
        if self.family in laws.EXTRA:
            return laws.draw(self.family, law, generator)
        if self.family == "gaussian":
            noise = torch.randn(
                law.loc.shape,
                generator=generator,
                device="cpu",
                dtype=law.loc.dtype,
            )
            return law.loc + noise * law.scale
        if self.family == "student_t":
            noise = generator.standard_t(law.df.numpy())
            return law.loc + torch.from_numpy(noise).float() * law.scale
        if self.family == "laplace":
            draws = generator.laplace(law.loc.numpy(), law.scale.numpy())
        elif self.family == "bernoulli":
            draws = generator.binomial(1, law.probs.numpy())
        elif self.family == "poisson":
            draws = generator.poisson(law.rate.numpy())
        else:
            # NumPy counts failures before n successes. PyTorch counts
            # successes before n failures, so their probabilities complement.
            probability = torch.sigmoid(-law.logits)
            draws = generator.negative_binomial(
                law.total_count.numpy(), probability.numpy()
            )
        return torch.from_numpy(draws).double()

    def forward(self, history, future, scale, generator=None, collector=None):
        raw = self.parameters_for(history, future, None)
        return self._value(raw, scale, generator, collector)


class FeedForward(Likelihood):
    """Predicts a vector of independent conditional parameters per window."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__(recipe)
        width = recipe.hidden_size
        self.encode = nn.Sequential(
            nn.Flatten(),
            nn.Linear(recipe.context * (covariates + 1), width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.leads = nn.Embedding(recipe.block_size, width)
        self.output = nn.Sequential(
            nn.Linear(width + covariates, width),
            nn.SiLU(),
            nn.Linear(width, self.width),
        )

    def parameters_for(self, history, future, previous):
        leads = self.leads.weight[: future.shape[1]]
        state = self.encode(history).unsqueeze(1) + leads
        return self.output(torch.cat((state, future), -1))


class _Autoregressive(Likelihood):
    """Conditions lead t on previous targets and lead t covariates."""

    def parameters_at_steps(self, inputs: torch.Tensor) -> torch.Tensor:
        """Maps a sequence of lagged targets to causal parameters."""
        raise NotImplementedError

    def parameters_for(self, history, future, previous):
        # A target is visible only when predicting subsequent timesteps.
        past = torch.cat((history[:, :, :1], previous[:, :-1, None]), dim=1)
        known = torch.cat((history[:, 1:, 1:], future), dim=1)
        inputs = torch.cat((past, known), dim=2)
        return self.parameters_at_steps(inputs)[:, -future.shape[1] :]

    def forward(self, history, future, scale, generator=None, collector=None):
        known = torch.cat((history[:, 1:, 1:], future), dim=1)
        past = history[:, :, :1]
        predictions = []
        for _ in range(future.shape[1]):
            inputs = torch.cat((past, known[:, : past.shape[1]]), dim=2)
            raw = self.parameters_at_steps(inputs)[:, -1:]
            value = self._value(raw, scale, generator, collector)
            predictions.append(value)
            lag = value / scale if self.original_units else value
            past = torch.cat((past, lag.float().unsqueeze(-1)), dim=1)
        return torch.cat(predictions, dim=1)


class DeepAR(_Autoregressive):
    """Learns a shared autoregressive likelihood across series."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__(recipe)
        cell = {"ar_gru": nn.GRU, "ar_rnn": nn.RNN}.get(
            recipe.architecture, nn.LSTM
        )
        self.recurrent = _neural_dropout.recurrent(cell, recipe, covariates + 1)
        self.output = nn.Linear(recipe.hidden_size, self.width)

    def parameters_at_steps(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.output(self.recurrent(inputs)[0])


class _GatedBlock(nn.Module):
    """A left-padded filter and gate with separate residual and skip paths."""

    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.filter_gate = nn.Sequential(
            nn.ConstantPad1d((dilation, 0), 0),
            nn.Conv1d(width, width * 2, 2, dilation=dilation),
        )
        self.residual = nn.Conv1d(width, width, 1)
        self.skip = nn.Conv1d(width, width, 1)

    def forward(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        signal, gate = self.filter_gate(values).chunk(2, dim=1)
        state = signal.tanh() * gate.sigmoid()
        return values + self.residual(state), self.skip(state)


class WaveNet(_Autoregressive):
    """Gated, dilated causal convolutions with a conditional output head."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__(recipe)
        width = recipe.hidden_size
        self.input = nn.Conv1d(covariates + 1, width, 1)
        depth = max(1, (recipe.context - 1).bit_length())
        self.blocks = nn.ModuleList(
            _GatedBlock(width, 2**index) for index in range(depth)
        )
        self.output = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(width, width, 1),
            nn.SiLU(),
            nn.Conv1d(width, self.width, 1),
        )

    def parameters_at_steps(self, inputs: torch.Tensor) -> torch.Tensor:
        state = self.input(inputs.transpose(1, 2))
        skip = torch.zeros_like(state)
        for block in self.blocks:
            state, contribution = block(state)
            skip = skip + contribution
        return self.output(skip).transpose(1, 2)


class Quantile(Likelihood):
    """Shares a point architecture across probability-conditioned forecasts."""

    def __init__(self, recipe: _Neural, network: nn.Module):
        super().__init__(recipe)
        self.network = network

    def parameters_for(self, history, future, previous):
        # Add the same probability to every timestamp in each copy of a
        # window. Keep these channels outside per-window normalization.
        batch = len(history)
        probabilities = history.new_tensor(self.levels) * 2 - 1

        def expand(inputs):
            copies = inputs.repeat_interleave(self.width, dim=0)
            levels = probabilities.repeat(batch).view(-1, 1, 1)
            return torch.cat(
                (copies, levels.expand(-1, inputs.size(1), 1)), dim=2
            )

        values = self.network(expand(history), expand(future))
        return values.view(batch, self.width, -1).transpose(1, 2)


class Parametric(Likelihood):
    """Learns one direct forecast per parameter under a joint log score."""

    def __init__(self, recipe: _Neural, constructor, covariates: int):
        super().__init__(recipe)
        self.network = constructor(recipe, covariates)
        self.extra = nn.ModuleList(
            constructor(recipe, covariates) for _ in range(self.width - 1)
        )

    def parameters_for(self, history, future, previous):
        return torch.stack(
            [part(history, future) for part in (self.network, *self.extra)],
            dim=-1,
        )
