# SPDX-License-Identifier: SUL-1.0
"""Direct block forecasters operating on normalized histories and covariates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as fn

from falak_ml.forecast import _neural_architecture as settings
from falak_ml.forecast import _neural_dropout

if TYPE_CHECKING:
    from falak_ml.forecast.neural import _Neural


class _Covariates(nn.Module):
    """Applies a separate linear correction at each lead when inputs exist."""

    def __init__(self, recipe: _Neural, count: int):
        super().__init__()
        self.history = (
            nn.Linear(count * recipe.context, recipe.block_size, bias=False)
            if count
            else None
        )
        self.future = nn.Linear(count, 1, bias=False) if count else None

    def forward(self, history, future):
        if self.history is None:
            return 0.0
        correction = self.history(history[:, :, 1:].flatten(1))
        return correction[:, : future.size(1)] + self.future(future).squeeze(-1)


class Linear(nn.Module):
    """Fits a normalized linear map, optionally separating moving trends."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__()
        self.window = recipe.kernel_size or 2 * min(12, recipe.context // 2) + 1
        self.project = nn.Linear(recipe.context, recipe.block_size)
        self.trend = (
            nn.Linear(recipe.context, recipe.block_size)
            if recipe.architecture == "dlinear"
            else None
        )
        if recipe.const_init:
            for layer in (self.project, self.trend):
                if layer is not None:
                    nn.init.constant_(layer.weight, 1.0 / recipe.context)
                    nn.init.zeros_(layer.bias)
        self.correction = _Covariates(recipe, covariates)

    def forward(self, history, future):
        values = history[:, :, 0]
        if self.trend is None:
            result = self.project(values)
        else:
            padding = ((self.window - 1) // 2, self.window // 2)
            padded = fn.pad(values[:, None], padding, mode="replicate")
            smooth = fn.avg_pool1d(padded, self.window, stride=1)[:, 0]
            result = self.project(values - smooth) + self.trend(smooth)
        return result[:, : future.size(1)] + self.correction(history, future)


def _dense(inputs: int, width: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, outputs)
    )


class _Mix(nn.Module):
    """Alternates time mixing across lags and feature mixing within a lag."""

    def __init__(self, recipe: _Neural, features: int):
        super().__init__()
        time, width = recipe.context, recipe.hidden_size
        self.before = recipe.normalize_before is not False
        self.time_norm = nn.LayerNorm((time, features))
        self.feature_norm = nn.LayerNorm((time, features))
        self.time = _dense(time, width, time)
        self.channel = _dense(features, recipe.ff_size or width, features)

    def forward(self, inputs):
        if not self.before:
            mixed = self.time(inputs.transpose(1, 2)).transpose(1, 2)
            state = self.time_norm(inputs + mixed)
            return self.feature_norm(state + self.channel(state))
        lags = self.time_norm(inputs).transpose(1, 2)
        state = inputs + self.time(lags).transpose(1, 2)
        return state + self.channel(self.feature_norm(state))


class Mixer(nn.Module):
    """Projects the time axis after residual mixer stages."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__()
        self.layers = nn.Sequential(
            *(
                _Mix(recipe, covariates + 1)
                for _ in range(recipe.num_blocks or 2)
            )
        )
        self.project = nn.Linear(recipe.context, recipe.block_size)
        self.future = (
            nn.Linear(covariates, 1, bias=False) if covariates else None
        )

    def forward(self, history, future):
        result = self.project(self.layers(history)[:, :, 0])[
            :, : future.size(1)
        ]
        if self.future is not None:
            result = result + self.future(future).squeeze(-1)
        return result


class _Residual(nn.Module):
    """Adds a projected skip around a nonlinear dense block."""

    def __init__(self, inputs: int, width: int, outputs: int):
        super().__init__()
        self.skip = nn.Linear(inputs, outputs)
        self.project = _dense(inputs, width, outputs)

    def forward(self, values):
        return self.skip(values) + self.project(values)


class DenseEncoder(nn.Module):
    """Encodes the full time span and decodes each lead with its features."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__()
        self.steps = recipe.block_size
        width = recipe.hidden_size
        reduced = min(covariates, max(1, width // 4))
        latent = recipe.decoder_output_dim or max(1, width // 4)
        inputs = recipe.context + reduced * (recipe.context + self.steps)
        self.features = (
            _Residual(covariates, width, reduced) if covariates else None
        )
        self.encoder = nn.Sequential(
            _Residual(inputs, width, width),
            *(
                _Residual(width, width, width)
                for _ in range((recipe.num_encoder_layers or 2) - 1)
            ),
        )
        depth = recipe.num_decoder_layers or 1
        # Keep the original parameter keys for one-layer decoder checkpoints.
        if depth == 1:
            self.decoder = _Residual(width, width, self.steps * latent)
        else:
            self.decoder = nn.Sequential(
                *(_Residual(width, width, width) for _ in range(depth - 1)),
                _Residual(width, width, self.steps * latent),
            )
        self.temporal = _Residual(
            latent + reduced, recipe.temporal_decoder_hidden or width, 1
        )
        self.skip = nn.Linear(recipe.context, self.steps)

    def forward(self, history, future):
        values = history[:, :, 0]
        size = future.size(1)
        inputs = values
        if self.features is not None:
            reduced = self.features(
                torch.cat([history[:, :, 1:], future], dim=1)
            )
            # Unrequested leads in the final block have no published inputs.
            padded = fn.pad(reduced, (0, 0, 0, self.steps - size))
            inputs = torch.cat([values, padded.flatten(1)], dim=1)
            future = reduced[:, -size:]
        latent = self.decoder(self.encoder(inputs))
        latent = latent.view(history.size(0), self.steps, -1)[:, :size]
        leads = self.temporal(torch.cat([latent, future], dim=2))
        return self.skip(values)[:, :size] + leads.squeeze(-1)


def _hidden(inputs, width, layers):
    """Builds the fully connected layers in a residual block."""
    for _ in range(layers):
        yield nn.Linear(inputs, width)
        yield nn.ReLU()
        inputs = width


class _Backcast(nn.Module):
    """Explains a pooled residual and predicts knots for the output block."""

    def __init__(
        self, recipe: _Neural, stride: int, past: int, future: int, width: int
    ):
        super().__init__()
        pool = nn.AvgPool1d if recipe.max_pool is False else nn.MaxPool1d
        self.pool = pool(stride, ceil_mode=True)
        self.past = recipe.context if past > 1 else None
        self.future = recipe.block_size if future > 1 else None
        length = (recipe.context + stride - 1) // stride
        inputs = (recipe.context + past - 1) // past
        knots = (recipe.block_size + future - 1) // future
        self.hidden = nn.Sequential(
            *_hidden(length, width, recipe.num_layers or 3)
        )
        self.backcast = nn.Linear(width, inputs)
        self.forecast = nn.Linear(width, knots)

    def forward(self, values):
        state = self.hidden(self.pool(values[:, None]).squeeze(1))
        past = _interpolate(self.backcast(state), self.past)
        future = _interpolate(self.forecast(state), self.future)
        return values - past, future


def _interpolate(knots, length):
    if length is None:
        return knots
    return fn.interpolate(
        knots[:, None], size=length, mode="linear", align_corners=False
    ).squeeze(1)


class ResidualStacks(nn.Module):
    """Sums forecasts from generic or multirate doubly residual blocks."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            _Backcast(recipe, *shape) for shape in settings.resolutions(recipe)
        )
        self.correction = _Covariates(recipe, covariates)

    def forward(self, history, future):
        residual = history[:, :, 0]
        result = self.correction(history, future)
        for block in self.blocks:
            residual, forecast = block(residual)
            result = result + forecast[:, : future.size(1)]
        return result


class _Temporal(nn.Module):
    """Causal residual convolutions over a configurable history."""

    def __init__(self, recipe: _Neural, inputs: int, width: int):
        super().__init__()
        self.project = nn.Conv1d(inputs, width, 1)
        layers = []
        kernel = recipe.kernel_size or 3
        for dilation in settings.dilations(
            recipe.context, kernel, recipe.dilation_base or 2, recipe.num_layers
        ):
            padding = (kernel - 1) * dilation
            convolution = nn.Conv1d(width, width, kernel, dilation=dilation)
            if recipe.weight_norm:
                nn.utils.parametrizations.weight_norm(convolution, dim=0)
            layers.append(
                nn.Sequential(
                    nn.ConstantPad1d((padding, 0), 0),
                    convolution,
                    nn.SiLU(),
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        state = self.project(history.transpose(1, 2))
        for layer in self.layers:
            state = state + layer(state)
        return state[:, :, -1]


def _decoder(recipe: _Neural, inputs: int) -> nn.Sequential:
    """Builds a shared projection from each lead's state to its target."""
    activation = {
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }[recipe.activation or "silu"]
    widths = recipe.hidden_fc_sizes
    layers = []
    for width in (recipe.hidden_size,) if widths is None else widths:
        layers.extend([nn.Linear(inputs, width), activation()])
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, 1))


class Network(nn.Module):
    """Predicts changes to the last observation for each lead in a block."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__()
        width = recipe.hidden_size
        inputs = covariates + 1
        recurrent = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}
        if recipe.architecture in recurrent:
            self.encoder = _neural_dropout.recurrent(
                recurrent[recipe.architecture], recipe, inputs
            )
        elif recipe.architecture == "tcn":
            self.encoder = _Temporal(recipe, inputs, width)
        else:
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(recipe.context * inputs, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
        self.leads = nn.Embedding(recipe.block_size, width)
        self.head = _decoder(recipe, width + covariates)

    def forward(
        self, history: torch.Tensor, future: torch.Tensor
    ) -> torch.Tensor:
        """Decodes each lead using only its own known covariates."""
        state = self.encoder(history)
        if isinstance(state, tuple):
            state = state[0][:, -1]
        leads = self.leads.weight[: future.shape[1]]
        inputs = torch.cat((state[:, None, :] + leads, future), dim=2)
        return self.head(inputs).squeeze(-1)


class _BasisStack(nn.Module):
    """Fits separate backcast and forecast coefficients with shared blocks."""

    def __init__(self, recipe: _Neural, basis: torch.Tensor, width: int):
        super().__init__()
        self.register_buffer("past", basis[:, : recipe.context])
        self.register_buffer("future", basis[:, recipe.context :])
        self.repeats = recipe.num_blocks or 3
        self.coefficients = nn.Sequential(
            *_hidden(recipe.context, width, recipe.num_layers or 2),
            nn.Linear(width, 2 * len(basis)),
        )

    def forward(self, residual):
        result = 0.0
        for _ in range(self.repeats):
            past, future = self.coefficients(residual).chunk(2, dim=-1)
            residual = residual - past @ self.past
            result = result + future @ self.future
        return residual, result


class Interpretable(nn.Module):
    """Decomposes forecasts into polynomial, harmonic and covariate terms."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__()
        time = torch.arange(-recipe.context, recipe.block_size).float()
        phase = time * (2 * torch.pi / recipe.context)
        unit = time / max(recipe.context, recipe.block_size)
        degree = recipe.trend_polynomial_degree
        size = 3 if degree is None else degree + 1
        trend = torch.stack([unit**power for power in range(size)])
        count = recipe.num_harmonics or min(8, recipe.context // 2)
        seasonal = [torch.ones_like(time)]
        for harmonic in range(1, count + 1):
            angle = harmonic * phase
            seasonal.append(angle.cos())
            if harmonic * 2 < recipe.context:
                seasonal.append(angle.sin())
        widths = settings.stack_widths(recipe)
        self.trend = _BasisStack(recipe, trend, widths[0])
        self.seasonal = _BasisStack(recipe, torch.stack(seasonal), widths[1])
        self.correction = _Covariates(recipe, covariates)

    def forward(self, history, future):
        residual, trend = self.trend(history[:, :, 0])
        _, seasonal = self.seasonal(residual)
        return (trend + seasonal)[:, : future.size(1)] + self.correction(
            history, future
        )
