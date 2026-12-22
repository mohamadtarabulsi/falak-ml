# SPDX-License-Identifier: SUL-1.0
"""Combine forecasts using effective sample sizes and prediction widths."""

from collections import abc
import dataclasses
import decimal

from falak_ml.calibration import isotonic


def estimate_concentration(
    rates: abc.Sequence[decimal.Decimal],
    weights: abc.Sequence[decimal.Decimal],
    *,
    fallback: decimal.Decimal,
    minimum: decimal.Decimal,
    maximum: decimal.Decimal,
    min_groups: int = 2,
) -> decimal.Decimal:
    """Estimates a beta prior's concentration by the method of moments.

    Assumes independent groups whose underlying rates follow a common
    beta distribution. The estimate subtracts the expected dispersion
    under a single Bernoulli rate to isolate between-group variation.

    Args:
        rates: Observed success proportions by group.
        weights: Effective sample sizes by group. Zero weights are omitted.
        fallback: Positive concentration for insufficient information.
        minimum: Positive lower bound for fitted concentrations.
        maximum: Upper bound when no excess dispersion is detected.
        min_groups: Minimum number of groups with positive weight.

    Returns:
        Bounded concentration, or the unmodified fallback for too few
        groups, a pooled rate of zero or one, or degenerate weights.

    Raises:
        ValueError: Inputs are misaligned, nonfinite or outside their domains.
    """
    if not all(x.is_finite() for x in (minimum, maximum, fallback)):
        raise ValueError("concentration limits must be finite")
    if not 0 < minimum <= maximum or fallback <= 0 or min_groups < 2:
        raise ValueError("invalid concentration limits or group minimum")
    groups = []
    for rate, weight in zip(rates, weights, strict=True):
        if isotonic.clamp(rate) != rate or not weight.is_finite() or weight < 0:
            raise ValueError("invalid rate or weight")
        if weight:
            groups.append((rate, weight))
    if len(groups) < min_groups:
        return fallback
    fitted = _moments(groups, minimum, maximum)
    return fallback if fitted is None else fitted


def _moments(
    groups: list[tuple[decimal.Decimal, decimal.Decimal]],
    minimum: decimal.Decimal,
    maximum: decimal.Decimal,
) -> decimal.Decimal | None:
    """Estimates concentration after removing within-group sampling noise."""
    total = sum(weight for _, weight in groups)
    mean = sum(rate * weight for rate, weight in groups) / total
    # Estimating the weighted mean consumes one degree of freedom. The
    # correction depends on how much weight each group contributes.
    scale = total - sum(weight**2 for _, weight in groups) / total
    if not 0 < mean < 1 or scale <= 0:
        return None
    sampling = mean * (1 - mean)
    dispersion = sum(weight * (rate - mean) ** 2 for rate, weight in groups)
    variance = (dispersion - (len(groups) - 1) * sampling) / scale
    if variance <= 0:
        return maximum
    return max(minimum, min(maximum, sampling / variance - 1))


def shrink(
    estimate: decimal.Decimal,
    prior_mean: decimal.Decimal,
    effective_size: decimal.Decimal,
    *,
    concentration: decimal.Decimal,
) -> decimal.Decimal:
    """Shrinks a calibrated probability toward a prior mean.

    Args:
        estimate: Probability from a local calibration fit.
        prior_mean: Probability from the broader population.
        effective_size: Effective number of observations behind the estimate.
        concentration: Positive number of prior pseudo-observations.

    Returns:
        Weighted average of the clipped probabilities, with weight
        effective_size / (effective_size + concentration) on the estimate.

    Raises:
        ValueError: Inputs are nonfinite or counts are invalid.
    """
    if not effective_size.is_finite() or effective_size < 0:
        raise ValueError("effective size must be finite and nonnegative")
    if not concentration.is_finite() or concentration <= 0:
        raise ValueError("concentration must be finite and positive")
    weight = effective_size / (effective_size + concentration)
    return isotonic.clamp(
        weight * isotonic.clamp(estimate)
        + (1 - weight) * isotonic.clamp(prior_mean)
    )


@dataclasses.dataclass(frozen=True)
class Evidence:
    """Evidence for one model, measured before the prediction being combined.

    Attributes:
        resolved: Number of resolved cases.
        effective_size: Sample size adjusted for dependence.
        band_width: Width on a scale common to all models. A negative value
            marks an invalid interval and assigns this model zero weight.

    Raises:
        ValueError: Sizes are inconsistent or a value is nonfinite.
    """

    resolved: int
    effective_size: decimal.Decimal
    band_width: decimal.Decimal

    def __post_init__(self) -> None:
        if (
            not self.band_width.is_finite()
            or not self.effective_size.is_finite()
        ):
            raise ValueError("width and effective size must be finite")
        if not 0 <= self.effective_size <= self.resolved:
            raise ValueError("effective size must lie between zero and count")


def model_weights(
    evidence: abc.Mapping[str, Evidence], *, min_resolved: int
) -> dict[str, decimal.Decimal]:
    """Weights models by effective size divided by one plus band width.

    Args:
        evidence: Model names mapped to their resolved evidence.
        min_resolved: Minimum number of resolved cases to use a forecast.

    Returns:
        Normalized weights, or all zeros if no model has positive weight.

    Raises:
        ValueError: The minimum count is negative.
    """
    if min_resolved < 0:
        raise ValueError("min_resolved cannot be negative")
    raw = {}
    for name, track in evidence.items():
        if track.resolved < min_resolved or track.band_width < 0:
            raw[name] = decimal.Decimal(0)
        else:
            raw[name] = track.effective_size / (1 + track.band_width)
    total = sum(raw.values())
    if not total:
        return raw
    return {name: value / total for name, value in raw.items()}


def combine(
    forecasts: abc.Mapping[str, decimal.Decimal],
    coefficients: abc.Mapping[str, decimal.Decimal],
) -> decimal.Decimal | None:
    """Averages available probabilities, renormalizing over shared keys.

    Args:
        forecasts: Model names mapped to forecast probabilities.
        coefficients: Nonnegative weights by model.

    Returns:
        Blended forecast or None when there is no usable weight.

    Raises:
        ValueError: A weight is invalid or a used forecast is out of bounds.
    """
    total = weighted_sum = decimal.Decimal(0)
    for name, weight in coefficients.items():
        if not weight.is_finite() or weight < 0:
            raise ValueError("weights must be finite and nonnegative")
        if not weight or name not in forecasts:
            continue
        probability = forecasts[name]
        if isotonic.clamp(probability) != probability:
            raise ValueError("forecasts must lie in [0, 1]")
        weighted_sum += probability * weight
        total += weight
    return weighted_sum / total if total else None
