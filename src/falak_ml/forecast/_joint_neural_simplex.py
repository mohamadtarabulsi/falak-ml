# SPDX-License-Identifier: SUL-1.0
"""Dirichlet head for targets that are shares of one total."""

import numpy as np
import torch
from scipy import special

# Keeps the log of a share finite when a series is close to zero.
_SMALLEST = 1e-6


def check(targets: torch.Tensor) -> None:
    """Requires positive shares that add up to one on every date."""
    totals = targets.sum(dim=1)
    if (targets <= 0).any() or (totals - 1).abs().max() > 1e-6:
        raise ValueError("dirichlet needs positive targets that sum to 1")


def concentration(raw: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    """Moves the latest shares and learns one precision per lead."""
    raw = raw.double()
    shares = last.clamp(min=_SMALLEST).log().to(raw) + raw[..., :-1]
    precision = 1 + torch.exp((raw[..., -1:] + 4).clamp(max=14))
    return shares.softmax(dim=-1) * precision + _SMALLEST


def loss(alpha, observed, weights=None) -> torch.Tensor:
    """Computes the joint negative log density per target."""
    observed = observed.to(alpha)
    total = alpha.sum(-1)
    values = (
        torch.lgamma(alpha).sum(-1)
        - torch.lgamma(total)
        - torch.special.xlogy(alpha - 1, observed).sum(-1)
    )
    if weights is not None:
        values = values * weights[..., 0]
    return values.mean() / alpha.size(-1)


def draw(alpha: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Normalizes gamma draws, which keeps every path on the simplex."""
    seed = torch.randint(2**62, (1,), generator=generator).item()
    rng = np.random.default_rng(seed)
    shapes = alpha.cpu().double().numpy()
    # Boosting the shape by one avoids gamma draws that underflow to zero.
    logs = np.log(rng.standard_gamma(shapes + 1))
    logs -= rng.standard_exponential(shapes.shape) / shapes
    return torch.from_numpy(special.softmax(logs, axis=-1))


def covariance(alpha: torch.Tensor) -> torch.Tensor:
    """Returns the covariance between shares at each lead."""
    alpha = alpha.cpu().double()
    total = alpha.sum(-1, keepdim=True)
    mean = alpha / total
    outer = mean.unsqueeze(-1) * mean.unsqueeze(-2)
    return (torch.diag_embed(mean) - outer) / (total.unsqueeze(-1) + 1)
