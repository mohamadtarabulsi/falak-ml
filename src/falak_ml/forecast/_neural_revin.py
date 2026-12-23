# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0 AND MIT
"""Normalizes just the context target, leaving auxiliary inputs unchanged."""

# Adapted from Darts 0.48.1 RINorm
# in darts/models/components/layer_norm_variants.py.
# Copyright 2019 Unit8 SA. License notice in THIRD_PARTY_NOTICES.md.
# Copyright (c) 2020 Phil Wang.
# Changes: statistics stay local to each call. The inverse handles a direct
# [B,H] output and uses the same positive scale as the forward transform.

import torch
from torch import nn


class RINorm(nn.Module):
    """Reversible instance normalization for one target per batch item."""

    def __init__(self, core, affine: bool, eps: float):
        super().__init__()
        self.core = core
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1))
            self.affine_bias = nn.Parameter(torch.zeros(1))

    def forward(self, history, future):
        """Computes each window's statistics only from its observed target."""
        x = history[:, :, :1]
        calc_dims = tuple(range(1, x.ndim - 1))
        mean = torch.mean(x, dim=calc_dims, keepdim=True).detach()
        stdev = torch.sqrt(
            torch.var(x, dim=calc_dims, keepdim=True, unbiased=False) + self.eps
        ).detach()
        x = (x - mean) / stdev
        if self.affine:
            weight = self.affine_weight.clamp_min(1e-5)
            x = x * weight
            x = x + self.affine_bias

        inputs = torch.cat((x, history[:, :, 1:]), dim=-1)
        prediction = self.core(inputs, future)
        if self.affine:
            prediction = (prediction - self.affine_bias) / weight
        return prediction * stdev.squeeze(-1) + mean.squeeze(-1)


def wrap(recipe, core):
    """Keeps existing parameter names and values when disabled."""
    options = recipe.use_reversible_instance_norm
    return RINorm(core, *options) if options else core
