# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0 AND MIT
"""TSMixer with conditioning on known values and per-series attributes."""

import torch
from torch import nn
from torch.nn import functional as fn

from falak_ml.forecast._neural_dropout import _Mask

# Adapted from Darts 0.48.1 darts/models/forecasting/tsmixer_model.py,
# Copyright 2019 Unit8 SA, and pytorch-tsmixer v0.2.0, Copyright 2023
# Konstantin Ditschuneit. See THIRD_PARTY_NOTICES.md. Falak supplies local
# dropout, channel layouts, partial blocks and one output per forecast head.


def _norm(recipe, features, before):
    """Skips scalar normalization, which would erase the entire signal."""
    if recipe.block_size * features == 1:
        return nn.Identity()
    if (recipe.normalize_before is not False) == before:
        return nn.LayerNorm((recipe.block_size, features))
    return nn.Identity()


def _dropout(recipe):
    return _Mask(recipe.dropout) if recipe.dropout else nn.Identity()


class _FeatureMixing(nn.Module):
    """Projects residuals when changing the number of channels."""

    def __init__(self, recipe, input_dim):
        super().__init__()
        output_dim = recipe.hidden_size
        ff_size = recipe.ff_size or output_dim
        self.projection = (
            nn.Linear(input_dim, output_dim)
            if input_dim != output_dim
            else nn.Identity()
        )
        self.norm_before = _norm(recipe, input_dim, True)
        self.fc1 = nn.Linear(input_dim, ff_size)
        self.activation = nn.ReLU()
        self.dropout1 = _dropout(recipe)
        self.fc2 = nn.Linear(ff_size, output_dim)
        self.dropout2 = _dropout(recipe)
        self.norm_after = _norm(recipe, output_dim, False)

    def forward(self, x):
        """Mixes features at each lead with shared feedforward weights."""
        x_proj = self.projection(x)
        x = self.norm_before(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        x = x_proj + x
        return self.norm_after(x)


class _TimeMixing(nn.Module):
    """Allows information to flow between leads in a direct forecast."""

    def __init__(self, recipe, input_dim):
        super().__init__()
        self.norm_before = _norm(recipe, input_dim, True)
        self.activation = nn.ReLU()
        self.dropout = _dropout(recipe)
        self.fc1 = nn.Linear(recipe.block_size, recipe.block_size)
        self.norm_after = _norm(recipe, input_dim, False)

    def forward(self, x):
        """Shares the same time transformation across channels."""
        x_temp = self.norm_before(x).transpose(1, 2)
        x_temp = self.activation(self.fc1(x_temp))
        x_temp = self.dropout(x_temp)
        x_temp = x + x_temp.transpose(1, 2)
        return self.norm_after(x_temp)


class _ConditionalMixerLayer(nn.Module):
    """Encodes static inputs separately for each mixer layer."""

    def __init__(self, recipe, input_dim, static_cov_dim):
        super().__init__()
        if static_cov_dim:
            self.feature_mixing_static = _FeatureMixing(recipe, static_cov_dim)
            input_dim += recipe.hidden_size
        else:
            self.feature_mixing_static = None
        self.time_mixing = _TimeMixing(recipe, input_dim)
        self.feature_mixing = _FeatureMixing(recipe, input_dim)

    def forward(self, x, x_static):
        """Conditions time and feature mixing on the series attributes."""
        if self.feature_mixing_static is not None:
            x_static_mixed = self.feature_mixing_static(x_static)
            x = torch.cat([x, x_static_mixed], dim=-1)
        x = self.time_mixing(x)
        return self.feature_mixing(x)


class ConditionalMixer(nn.Module):
    """Adapts the Darts _TSMixerModule for pooled Falak training windows."""

    def __init__(self, recipe, covariates, *, layout, original):
        super().__init__()
        self.steps = recipe.block_size
        self.known = original - sum(layout)
        self.past = layout[0]
        self.quantile = int(recipe.likelihood == "quantile")
        dynamic = self.known + self.quantile
        self.static = covariates - self.past - dynamic

        self.fc_hist = nn.Linear(recipe.context, self.steps)
        self.feature_mixing_hist = _FeatureMixing(
            recipe, 1 + self.past + dynamic
        )
        self.feature_mixing_future = (
            _FeatureMixing(recipe, dynamic) if dynamic else None
        )
        inputs = recipe.hidden_size * (1 + int(dynamic > 0))
        self.conditional_mixer = nn.ModuleList()
        for _ in range(recipe.num_blocks or 2):
            self.conditional_mixer.append(
                _ConditionalMixerLayer(recipe, inputs, self.static)
            )
            inputs = recipe.hidden_size
        self.fc_out = nn.Linear(recipe.hidden_size, 1)

    def _dynamic(self, channels):
        """Extracts only future-known features and the optional probability."""
        values = channels[:, :, : self.known]
        if self.quantile:
            values = torch.cat((values, channels[:, :, -1:]), dim=-1)
        return values

    def forward(self, history, future):
        """Projects history and conditions on the supplied part of the block."""
        size = future.size(1)
        start = 1 + self.known
        stop = start + self.past
        x = torch.cat(
            (
                history[:, :, :1],
                history[:, :, start:stop],
                self._dynamic(history[:, :, 1:]),
            ),
            dim=-1,
        )
        x = self.fc_hist(x.transpose(1, 2)).transpose(1, 2)
        x = self.feature_mixing_hist(x)
        if self.feature_mixing_future is not None:
            x_future = fn.pad(
                self._dynamic(future), (0, 0, 0, self.steps - size)
            )
            x_future = self.feature_mixing_future(x_future)
            x = torch.cat([x, x_future], dim=-1)
        x_static = history[:, -1:, stop : stop + self.static].repeat(
            1, self.steps, 1
        )
        for mixing_layer in self.conditional_mixer:
            x = mixing_layer(x, x_static=x_static)
        return self.fc_out(x)[:, :size, 0]
