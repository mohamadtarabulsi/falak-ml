# SPDX-License-Identifier: SUL-1.0
"""Maps neural outputs to supported distributions and original-unit reports."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import distributions as dist
from torch.nn import functional

from falak_ml.forecast import _neural_windows as windows

EXTRA = {
    "beta",
    "cauchy",
    "continuous_bernoulli",
    "exponential",
    "gamma",
    "geometric",
    "gumbel",
    "half_normal",
    "log_normal",
    "weibull",
}
_NAMES = {
    "bernoulli": ("probs",),
    "beta": ("concentration1", "concentration0"),
    "cauchy": ("loc", "scale"),
    "continuous_bernoulli": ("probs",),
    "exponential": ("rate",),
    "gamma": ("concentration", "rate"),
    "gaussian": ("loc", "scale"),
    "geometric": ("probs",),
    "gumbel": ("loc", "scale"),
    "half_normal": ("scale",),
    "laplace": ("loc", "scale"),
    "log_normal": ("loc", "scale"),
    "negative_binomial": ("total_count", "probs"),
    "poisson": ("rate",),
    "student_t": ("loc", "scale", "df"),
    "weibull": ("scale", "concentration"),
}


def build(family: str, raw: torch.Tensor, scale: torch.Tensor):
    """Links unconstrained logits to conditional parameters in the loss."""
    if family in ("cauchy", "gumbel"):
        law = dist.Cauchy if family == "cauchy" else dist.Gumbel
        return law(
            raw[..., 0],
            functional.softplus(raw[..., 1]) + 0.03,
            validate_args=False,
        )
    # Compute positive parameters at the same precision as the target.
    raw = raw.to(scale)
    first = raw[..., 0]
    if family == "continuous_bernoulli":
        return dist.ContinuousBernoulli(
            logits=first.clamp(-12, 12), validate_args=False
        )
    positive = functional.softplus(raw) + 1e-6
    amount = positive[..., 0] * scale
    if family == "geometric":
        return dist.Geometric(probs=1 / (1 + amount), validate_args=False)
    if family == "half_normal":
        return dist.HalfNormal(amount, validate_args=False)
    if family == "exponential":
        return dist.Exponential(1 / amount, validate_args=False)
    shape = positive[..., 1]
    if family == "gamma":
        return dist.Gamma(shape, shape / amount, validate_args=False)
    if family == "beta":
        return dist.Beta(positive[..., 0], shape, validate_args=False)
    # Bound the log-domain spread and Weibull shape to keep moments finite.
    if family == "log_normal":
        return dist.LogNormal(
            scale.log() + first, shape.clamp(0.03, 3), validate_args=False
        )
    return dist.Weibull(amount, shape.clamp(0.25, 5), validate_args=False)


def _unit_interval(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inverts the continuous Bernoulli CDF with its uniform limit."""
    uniform = rng.random(logits.shape)
    draws = np.log1p(uniform * np.expm1(logits))
    return np.divide(draws, logits, out=uniform, where=logits != 0)


def draw(family: str, law, rng: np.random.Generator) -> torch.Tensor:
    """Samples on the same support as the fitted probability law."""
    if family == "beta":
        values = rng.beta(
            law.concentration1.numpy(), law.concentration0.numpy()
        )
    elif family == "cauchy":
        noise = rng.standard_cauchy(law.loc.shape)
        values = law.loc.numpy() + noise * law.scale.numpy()
    elif family == "continuous_bernoulli":
        values = _unit_interval(law.logits.numpy(), rng)
    elif family == "exponential":
        values = rng.exponential(1 / law.rate.numpy())
    elif family == "gamma":
        values = rng.gamma(law.concentration.numpy(), 1 / law.rate.numpy())
    elif family == "geometric":
        values = rng.geometric(law.probs.numpy()) - 1
    elif family == "gumbel":
        values = rng.gumbel(law.loc.numpy(), law.scale.numpy())
    elif family == "half_normal":
        values = np.abs(rng.normal(scale=law.scale.numpy()))
    elif family == "log_normal":
        values = rng.lognormal(law.loc.numpy(), law.scale.numpy())
    else:
        values = rng.weibull(law.concentration.numpy()) * law.scale.numpy()
    return torch.from_numpy(values).double()


def parameters(family: str, law) -> torch.Tensor:
    """Packs the parameters in a consistent order for each family."""
    return torch.stack([getattr(law, key) for key in _NAMES[family]], dim=-1)


def unscale(family: str, values, center, scale) -> torch.Tensor:
    """Restores normalized locations and scales, leaving shapes unchanged."""
    if family in windows.ORIGINAL:
        return values
    if family == "quantile":
        return center[..., None] + scale[..., None] * values
    location = center + scale * values[..., 0]
    spread = scale * values[..., 1]
    return torch.cat(
        (location[..., None], spread[..., None], values[..., 2:]), dim=-1
    )


def attach(
    frame: pd.DataFrame, family: str, chunks: list[torch.Tensor]
) -> None:
    """Labels the conditional parameters in series-major forecast order."""
    values = torch.cat(chunks, dim=1).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite neural parameters. Rescale inputs.")
    frame["likelihood"] = family
    frame[list(_NAMES[family])] = values.reshape(len(frame), -1)
