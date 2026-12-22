# SPDX-License-Identifier: SUL-1.0
"""Gaussian and Student-t heads with one covariance across targets."""

import math

import numpy as np
import torch
from scipy import special
from torch.nn import functional


def cholesky(raw, size):
    """Decodes a positive-definite covariance through its Cholesky factor."""
    rows, cols = torch.tril_indices(size, size, device=raw.device)
    factor = raw.new_zeros((*raw.shape[:-1], size, size))
    # Limit off-diagonal magnitudes as the component count increases.
    factor[..., rows, cols] = torch.where(
        rows == cols,
        functional.softplus(raw) + 0.05,
        raw.tanh() / math.sqrt(size),
    )
    return factor


def student_loss(df, whitened, log_scale, weights=None):
    """Computes joint Student negative log density per target."""
    size = whitened.size(-1)
    distance = whitened.square().sum(-1)
    nll = (
        torch.lgamma(df / 2)
        - torch.lgamma((df + size) / 2)
        + (size / 2) * torch.log(df * math.pi)
        + log_scale.sum(-1)
        + ((df + size) / 2) * torch.log1p(distance / df)
    )
    if weights is not None:
        nll = nll * weights[..., 0]
    return nll.mean() / size


def radial(df, generator):
    """Draws one shared inverse chi scale per path and lead."""
    shape = df.cpu().double().numpy() / 2
    uniform = torch.rand(
        df.shape, generator=generator, device="cpu", dtype=torch.float64
    )
    gamma = special.gammaincinv(shape, uniform.clamp_min(1e-300).numpy())
    return torch.from_numpy(np.sqrt(shape / gamma))


def moments(factor, scale, df, roll):
    """Restores conditional covariance in target units along the point path."""
    lower = factor[0, :roll].cpu().double() * scale[0, :, :, None]
    covariance = lower @ lower.transpose(-2, -1)
    if df is not None:
        df = df[0, :roll].cpu().double()
        covariance *= (df / (df - 2))[:, None, None]
    if not torch.isfinite(covariance).all():
        raise ValueError("Nonfinite joint neural covariance")
    return covariance, df
