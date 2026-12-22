# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0 AND MIT
"""Linear forecasts that learn interactions between aligned components."""

import torch
from torch import nn
from torch.nn import functional

# Adapted from Darts 0.48.1 darts/models/forecasting/dlinear.py and nlinear.py,
# Copyright 2019 Unit8 SA. See THIRD_PARTY_NOTICES.md. Falak uses context
# normalization, release masks, joint distribution heads and partial blocks.


class JointLinear(nn.Module):
    """Projects the full historical panel onto each lead and output channel."""

    def __init__(self, recipe, size, channels, layout, outputs):
        super().__init__()
        self.size = size
        self.outputs = outputs
        self.student = recipe.likelihood == "student_t"
        self.simplex = recipe.likelihood == "dirichlet"
        self.layout = tuple(size * columns for columns in layout)
        self.scheduled = channels - sum(self.layout)
        self.window = recipe.kernel_size or 2 * min(12, recipe.context // 2) + 1

        def linear(inputs, width):
            layer = nn.Linear(inputs, width)
            if recipe.const_init:
                nn.init.constant_(layer.weight, 1.0 / inputs)
            return layer

        fixed = self.layout[1]
        inputs = recipe.context * (size + channels - fixed)
        width = recipe.block_size * outputs
        if recipe.architecture == "dlinear":
            self.linear_seasonal = linear(inputs, width)
            self.linear_trend = linear(inputs, width)
            self.layer = None
        else:
            self.layer = linear(inputs, width)
        if self.scheduled:
            self.linear_fut_cov = linear(self.scheduled, outputs)
        if fixed:
            self.linear_static_cov = linear(fixed, width)

    def _history(self, history):
        """Separates each target and dynamic feature into trend and residual."""
        if self.layer is not None:
            return self.layer(history.flatten(1))
        padding = ((self.window - 1) // 2, self.window // 2)
        padded = functional.pad(history.transpose(1, 2), padding, "replicate")
        trend = functional.avg_pool1d(padded, self.window, stride=1)
        trend = trend.transpose(1, 2)
        seasonal = self.linear_seasonal((history - trend).flatten(1))
        return seasonal + self.linear_trend(trend.flatten(1))

    def forward(self, inputs, future):
        """Excludes log levels and routes static columns to their own head."""
        fixed = self.layout[1]
        end = inputs.size(2) - fixed
        dynamic = inputs[..., 2 * self.size : end]
        history = torch.cat((inputs[..., : self.size], dynamic), dim=2)
        raw = self._history(history)
        count = future.size(1)
        result = raw.view(len(inputs), -1, self.outputs)[:, :count]
        if self.scheduled:
            result = result + self.linear_fut_cov(future[..., : self.scheduled])
        if fixed:
            static = self.linear_static_cov(inputs[:, 0, end:])
            result = (
                result + static.view(len(inputs), -1, self.outputs)[:, :count]
            )
        return result
