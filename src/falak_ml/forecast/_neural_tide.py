# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0 AND MIT
"""Temporal dense encoder with dedicated observed and known projections."""

import torch
from torch import nn
from torch.nn import functional as fn

# Adapted from _ResidualBlock and _TideModule in Darts 0.48.1,
# darts/models/forecasting/tide_model.py. Copyright 2019 Unit8 SA.
# See THIRD_PARTY_NOTICES.md. Falak supplies local dropout, separate parameter
# heads, padded partial blocks, and an optional quantile input channel.


class _ResidualBlock(nn.Module):
    """Adds a learned linear skip, keeping scalar outputs informative."""

    def __init__(self, input_dim, hidden_size, output_dim, use_layer_norm):
        super().__init__()
        self.dense = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim),
        )
        self.skip = nn.Linear(input_dim, output_dim)
        # Normalizing one value would erase all signal and upstream gradients.
        self.layer_norm = (
            nn.LayerNorm(output_dim)
            if use_layer_norm and output_dim > 1
            else None
        )

    def forward(self, x):
        """Projects each row through a residual block."""
        x = self.dense(x) + self.skip(x)
        if self.layer_norm is not None:
            x = self.layer_norm(x)
        return x


def _projection(role, columns, controls, width, norm):
    """Returns the identity for raw or absent covariate groups."""
    outputs = controls.get(f"temporal_width_{role}", 4)
    if not columns or not outputs:
        return nn.Identity(), columns
    hidden = controls.get(f"temporal_hidden_size_{role}", width)
    return _ResidualBlock(columns, hidden, outputs, norm), outputs


class TiDE(nn.Module):
    """Encodes past-only, full-span and static inputs on distinct paths."""

    def __init__(self, recipe, covariates, *, layout, original):
        super().__init__()
        controls = dict(recipe.tide)
        self.steps = recipe.block_size
        self.known = original - sum(layout)
        self.quantile = int(recipe.likelihood == "quantile")
        self.past = layout[0]
        self.static = covariates - self.known - self.past - self.quantile
        width = recipe.hidden_size
        norm = controls.get("use_layer_norm", False)
        self.past_cov_projection, observed = _projection(
            "past", self.past, controls, width, norm
        )
        self.future_cov_projection, known = _projection(
            "future", self.known + self.quantile, controls, width, norm
        )
        inputs = (
            recipe.context * (1 + observed)
            + (recipe.context + self.steps) * known
            + self.static
        )
        latent = recipe.decoder_output_dim or max(1, width // 4)
        self.encoders = nn.Sequential(
            _ResidualBlock(inputs, width, width, norm),
            *(
                _ResidualBlock(width, width, width, norm)
                for _ in range((recipe.num_encoder_layers or 2) - 1)
            ),
        )
        self.decoders = nn.Sequential(
            *(
                _ResidualBlock(width, width, width, norm)
                for _ in range((recipe.num_decoder_layers or 1) - 1)
            ),
            _ResidualBlock(width, width, latent * self.steps, norm),
        )
        self.temporal_decoder = _ResidualBlock(
            latent + known, recipe.temporal_decoder_hidden or width, 1, norm
        )
        self.lookback_skip = nn.Linear(recipe.context, self.steps)

    def _dynamic(self, channels):
        known = channels[:, :, : self.known]
        if self.quantile:
            return torch.cat((known, channels[:, :, -1:]), dim=2)
        return known

    def forward(self, history, future):
        """Uses only the supplied known leads, even in the final short block."""
        size = future.size(1)
        values = history[:, :, 0]
        inputs = [values]
        boundary = 1 + self.known
        if self.past:
            observed = history[:, :, boundary : boundary + self.past]
            inputs.append(self.past_cov_projection(observed).flatten(1))
        projected = None
        if self.known or self.quantile:
            dynamic = torch.cat(
                (self._dynamic(history[:, :, 1:]), self._dynamic(future)), dim=1
            )
            projected = self.future_cov_projection(dynamic)
            padded = fn.pad(projected, (0, 0, 0, self.steps - size))
            inputs.append(padded.flatten(1))
        if self.static:
            start = boundary + self.past
            inputs.append(history[:, -1, start : start + self.static])
        encoded = self.encoders(torch.cat(inputs, dim=1))
        decoded = self.decoders(encoded).view(values.size(0), self.steps, -1)
        leads = decoded[:, :size]
        if projected is not None:
            leads = torch.cat((leads, projected[:, -size:]), dim=2)
        forecast = self.temporal_decoder(leads).squeeze(-1)
        return self.lookback_skip(values)[:, :size] + forecast
