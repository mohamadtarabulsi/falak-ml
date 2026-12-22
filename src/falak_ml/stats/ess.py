# SPDX-License-Identifier: SUL-1.0
"""Effective sample sizes for clustered outcomes and related tests."""

from collections import abc
import decimal

from falak_ml.stats import _distributions
from falak_ml.stats import metrics

_D = decimal.Decimal
_AXES = abc.Mapping[str, abc.Sequence[abc.Hashable]]
_OUTCOMES = abc.Sequence[_D | int]
normal_orthant_on_diagonal = _distributions.orthant


def _clamp(rho: _D) -> _D:
    if not rho.is_finite():
        raise ValueError("Correlations must be finite")
    return min(_D(1), max(_D(0), rho))


def _one_way_anova(
    outcomes: _OUTCOMES,
    batch_keys: abc.Sequence[abc.Hashable],
    *,
    upper_bound: bool,
) -> tuple[_D, _D]:
    """Returns a nonnegative ICC and the size-biased mean cluster size."""
    count = len(outcomes)
    if not count or count != len(batch_keys):
        raise ValueError("Expected a cluster label for each outcome")
    batches: dict[abc.Hashable, list[_D]] = {}
    for key, outcome in zip(batch_keys, outcomes):
        # A missing key provides no evidence that two events are related.
        batches.setdefault(object() if key is None else key, []).append(
            _D(outcome)
        )
    groups = len(batches)
    # Sampling an observation weights each cluster by its own size.
    weighted_size = _D(sum(len(v) ** 2 for v in batches.values())) / count
    if groups == 1:
        return _D(1), weighted_size
    if groups == count:
        return _D(0), weighted_size
    grand_mean = sum(outcomes, _D(0)) / count
    between, within = _D(0), _D(0)
    for values in batches.values():
        mean = sum(values, _D(0)) / len(values)
        between += len(values) * (mean - grand_mean) ** 2
        within += sum((x - mean) ** 2 for x in values)
    if not within:
        return _D(1), weighted_size
    between /= groups - 1
    within /= count - groups
    # A lower F quantile yields an upper bound on the variance ratio.
    # Multiplying the denominator avoids a second division.
    if upper_bound and groups < 10:
        within *= _distributions.f_lower_decile(groups - 1, count - groups)
    # Unequal groups need a separate size correction for the ANOVA
    # mean squares. The design effect still uses the size-biased mean.
    adjusted_size = (count - weighted_size) / (groups - 1)
    ratio = (between - within) / (between + (adjusted_size - 1) * within)
    return _clamp(ratio), weighted_size


def rho_bar_icc(
    outcomes: _OUTCOMES, batch_keys: abc.Sequence[abc.Hashable]
) -> _D:
    """Estimates a one-way intraclass correlation for unequal cluster sizes.

    Args:
        outcomes: Numeric observations.
        batch_keys: Cluster labels, with each missing label treated separately.

    Returns:
        Nonnegative point estimate. A single group or zero within-group
        variation implies perfect dependence. Multiple singleton groups
        give zero because no pair shares a group.

    Raises:
        ValueError: If inputs are empty or misaligned.
    """
    return _one_way_anova(outcomes, batch_keys, upper_bound=False)[0]


def worst_channel_rho(outcomes: _OUTCOMES, axis_keys: _AXES) -> _D:
    """Finds the strongest observed within-group correlation.

    Args:
        outcomes: Numeric observations.
        axis_keys: One vector of cluster labels per grouping variable.

    Returns:
        Maximum point estimate across axes, or zero for no axes.

    Raises:
        ValueError: For an empty or misaligned axis.
    """
    return max(
        (rho_bar_icc(outcomes, keys) for keys in axis_keys.values()),
        default=_D(0),
    )


def kish_ess_deff(
    outcomes: _OUTCOMES,
    *,
    axis_keys: _AXES,
    factor_rho: _D | None = None,
    thin_evidence_ucb: bool = True,
) -> _D:
    """Estimates effective size using the largest marginal design effect.

    Each axis contributes 1 + (size - 1) * rho, where size is the mean
    cluster size experienced by an observation. The design effect is at
    least one plus the largest axis or factor correlation, even when most
    observations belong to singleton clusters.

    Args:
        outcomes: Numeric observations.
        axis_keys: One vector of cluster labels per grouping variable.
        factor_rho: Optional common-factor indicator correlation.
        thin_evidence_ucb: Use the one-sided 90% ICC upper bound with
            fewer than ten clusters. This is approximate for unequal sizes.

    Returns:
        Count divided by the largest design effect, bounded by one and the
        observed count. Empty data yields zero.

    Raises:
        ValueError: For a misaligned axis or nonfinite factor correlation.
    """
    if not outcomes:
        return _D(0)
    worst = _D(0) if factor_rho is None else _clamp(factor_rho)
    design = _D(1)
    for groups in axis_keys.values():
        rho, size = _one_way_anova(
            outcomes, groups, upper_bound=thin_evidence_ucb
        )
        worst = max(worst, rho)
        design = max(design, 1 + (size - 1) * rho)
    return max(_D(1), _D(len(outcomes)) / max(design, 1 + worst))


def factor_indicator_correlation(level: _D, median_icc: _D) -> _D:
    """Translates a median indicator correlation under a Gaussian copula.

    Args:
        level: Target quantile strictly between zero and one.
        median_icc: Observed median indicator correlation.

    Returns:
        Correlation of the threshold indicators at the target level.

    Raises:
        ValueError: For an invalid level or nonfinite correlation.
    """
    if not level.is_finite() or not 0 < level < 1:
        raise ValueError("Quantile level outside (0, 1)")
    icc = _clamp(median_icc)
    if icc in (0, 1) or level == _D("0.5"):
        return icc
    # Complementing both indicators preserves their correlation. Gaussian
    # symmetry lets us work in the smaller tail to reduce cancellation.
    tail = min(level, 1 - level)
    latent = _distributions.latent_correlation(icc)
    joint = _distributions.orthant(_distributions.inverse_normal(tail), latent)
    return _clamp((joint - tail**2) / (tail * (1 - tail)))


def scalar_rho_shrink_weight(rho: _D) -> _D:
    """Converts a correlation to a conservative scalar weight.

    Args:
        rho: Finite correlation, clipped to the unit interval.

    Returns:
        Reciprocal of one plus the nonnegative correlation.

    Raises:
        ValueError: If rho is nonfinite.
    """
    return 1 / (1 + _clamp(rho))


def sample_weight(*, ess: _D, n: int) -> _D:
    """Computes weight per observation.

    Args:
        ess: Effective observation count.
        n: Number of observations.

    Returns:
        Effective count fraction, bounded by one over n and one.

    Raises:
        ValueError: If the observation count is nonpositive.
    """
    if n <= 0:
        raise ValueError("The sample size must be positive")
    return min(_D(1), max(_D(1), ess) / n)


def required_shadow_n(deff_used: _D, *, target_ess: _D) -> int:
    """Calculates the sample size needed under a design effect.

    Args:
        deff_used: Estimated design effect, floored at one.
        target_ess: Desired effective count.

    Returns:
        Required observation count rounded up.
    """
    needed = max(_D(1), deff_used) * target_ess
    return int(needed.to_integral_value(rounding=decimal.ROUND_CEILING))


def bh_qvalues(pvalues: abc.Sequence[_D]) -> list[_D]:
    """Applies the Benjamini-Hochberg multiple-testing adjustment.

    Args:
        pvalues: Nonempty sequence of probabilities.

    Returns:
        Adjusted probabilities in the original order.

    Raises:
        ValueError: For missing, nonfinite or out-of-range inputs.
    """
    if not pvalues or any(
        not p.is_finite() or not 0 <= p <= 1 for p in pvalues
    ):
        raise ValueError("Expected one or more valid probabilities")
    count = len(pvalues)
    indices = sorted(range(count), key=pvalues.__getitem__)
    adjusted = [_D(1)] * count
    running = _D(1)
    # The suffix minimum keeps adjusted values monotone, including ties.
    for rank in range(count, 0, -1):
        index = indices[rank - 1]
        running = min(running, pvalues[index] * count / rank)
        adjusted[index] = running
    return adjusted


def sharpe_pvalue_ess(returns: abc.Sequence[_D], ess_value: _D) -> _D:
    """Approximates the one-sided p-value for a positive per-period Sharpe.

    Args:
        returns: Simple returns.
        ess_value: Effective observation count. Apply any cap before calling.

    Returns:
        Upper-tail normal probability for Sharpe times the square root of
        the effective count, or one for insufficient evidence.
    """
    if len(returns) < 4 or ess_value < 2:
        return _D(1)
    ratio = metrics.defined_sharpe(returns, periods_per_year=1)
    if ratio is None:
        return _D(1)
    return _distributions.normal_cdf(-ratio * ess_value.sqrt())


def pbo_forward_shadow(
    returns: abc.Sequence[_D],
    *,
    effective_trials: int | _D,
    split_fractions: abc.Sequence[_D] | None = None,
) -> _D | None:
    """Measures Sharpe deterioration on forward splits as a diagnostic.

    Each distinct cut must leave at least two observations on each side.
    If none qualify, split at the midpoint. Each decline contributes one
    to the numerator, regardless of its magnitude.

    Args:
        returns: Chronological single-trial returns.
        effective_trials: Denominator for the deterioration count.
        split_fractions: Candidate fractions of data assigned to training.

    Returns:
        Capped ratio of declines to effective trials, or None with too
        little evidence. Use CSCV for comparable multiple-trial data.
    """
    count = len(returns)
    if count < 4 or effective_trials < 2:
        return None
    cuts = {int(count * f) for f in split_fractions or () if 0 < f < 1}
    valid = {i for i in cuts if 2 <= i <= count - 2} or {count // 2}
    declines = sum(
        metrics.sharpe_from_returns(returns[i:], periods_per_year=1)
        < metrics.sharpe_from_returns(returns[:i], periods_per_year=1)
        for i in valid
    )
    return min(_D(1), _D(declines) / effective_trials)
