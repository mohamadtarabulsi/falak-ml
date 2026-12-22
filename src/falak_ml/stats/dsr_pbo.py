# SPDX-License-Identifier: SUL-1.0
"""Deflated Sharpe ratio and probability of backtest overfitting.

All Sharpe values used in inference are per observation. Annualization is
available separately for display through sharpe_from_returns.
"""

from collections import abc
import decimal
import math

from falak_ml.stats import _distributions
from falak_ml.stats import ess
from falak_ml.stats import metrics
from falak_ml.stats import pbo

_D = decimal.Decimal
_EULER = _D("0.57721566490153286060651209008240243104215933593992")
sharpe_from_returns = metrics.sharpe_from_returns
defined_sharpe = metrics.defined_sharpe
max_drawdown = metrics.max_drawdown
calmar_from_curve = metrics.calmar_from_curve
compute_pbo_cscv = pbo.compute_pbo_cscv
compute_episode_pbo = pbo.compute_episode_pbo
compute_family_episode_pbo = pbo.compute_family_episode_pbo


def research_trials(
    *,
    n_base_models: int,
    n_feature_variants: int,
    cumulative_trials: int | None = None,
) -> int:
    """Counts candidate specifications evaluated during selection.

    Args:
        n_base_models: Number of candidate models.
        n_feature_variants: Number of candidate feature sets per model.
        cumulative_trials: Optional lower bound from earlier research.

    Returns:
        Candidate count, floored at one.
    """
    local = max(1, n_base_models) * max(1, n_feature_variants)
    return max(local, cumulative_trials or 1)


def expected_max_sharpe(n_trials: int, *, sample_sharpe_var: _D = _D(1)) -> _D:
    """Approximates the best Sharpe among independent, zero-mean normal draws.

    The extreme-value approximation weights two normal quantiles using
    the Euler–Mascheroni constant.

    Args:
        n_trials: Independent candidate count.
        sample_sharpe_var: Sampling variance under the null.

    Returns:
        Expected best Sharpe, zero for a single trial.

    Raises:
        ValueError: For a nonpositive trial count or negative variance.
    """
    if n_trials < 1 or sample_sharpe_var < 0:
        raise ValueError("Expected positive trials and nonnegative variance")
    if n_trials == 1:
        return _D(0)
    # Use symmetry so that 1 - 1/n cannot round to one for large n.
    first = -_distributions.inverse_normal(_D(1) / n_trials)
    second = -_distributions.inverse_normal(_D(-1).exp() / n_trials)
    return sample_sharpe_var.sqrt() * ((1 - _EULER) * first + _EULER * second)


def _variance_factor(sr: _D, skew: _D, kurtosis: _D) -> _D:
    """Returns the moment correction to Sharpe sampling variance."""
    baseline = 1 + sr**2 / 2
    estimate = 1 - skew * sr + (kurtosis - 1) * sr**2 / 4
    # Fall back to the Gaussian variance for inconsistent moments. With
    # heavy tails, also prevent skew from lowering it below that baseline.
    if estimate <= 0 or (kurtosis > 3 and estimate < baseline):
        return baseline
    return estimate


def compute_dsr(
    returns: abc.Sequence[_D],
    *,
    n_trials: int = 1,
    skew: _D | None = None,
    kurtosis: _D | None = None,
    sharpe: _D | None = None,
    n_eff: _D | None = None,
) -> _D:
    """Estimates the probability of beating the expected best null Sharpe.

    The trial count models selection among candidates. The effective
    observation count controls both the spread of the null Sharpe estimates
    and the sampling error of the selected candidate.

    Args:
        returns: Simple returns at a common frequency.
        n_trials: Number of independent specifications considered.
        skew: Optional population skewness override.
        kurtosis: Optional Pearson kurtosis override (Gaussian value three).
        sharpe: Optional per-period Sharpe override.
        n_eff: Optional effective count, capped at the observation count.

    Returns:
        Deflated Sharpe probability. Returns zero for fewer than four
        observations, a zero ratio, or at most one effective observation.

    Raises:
        ValueError: If the number of trials is nonpositive.
    """
    if n_trials < 1:
        raise ValueError("Expected a positive trial count")
    count = _D(len(returns))
    dof = (count if n_eff is None else min(count, n_eff)) - 1
    if count < 4 or dof <= 0:
        return _D(0)
    if sharpe is None:
        sharpe = sharpe_from_returns(returns, periods_per_year=1)
    if not sharpe:
        return _D(0)
    measured_skew, measured_kurtosis = metrics.population_moments(returns)
    variance = (
        _variance_factor(
            sharpe,
            measured_skew if skew is None else skew,
            measured_kurtosis if kurtosis is None else kurtosis,
        )
        / dof
    )
    # The selection penalty uses the null, independent of observed moments.
    benchmark = expected_max_sharpe(n_trials, sample_sharpe_var=1 / dof)
    return _distributions.normal_cdf((sharpe - benchmark) / variance.sqrt())


def minimum_track_record(
    returns: abc.Sequence[_D],
    *,
    n_trials: int = 1,
    confidence: _D = _D("0.95"),
) -> int | None:
    """Counts the observations at which compute_dsr reaches a confidence.

    This is the minimum track record length of Bailey and López de Prado
    (2012) measured against the expected best Sharpe of n_trials. It keeps
    the observed Sharpe ratio, skewness and kurtosis.

    Args:
        returns: Simple returns at a common frequency, at least four.
        n_trials: Number of independent specifications considered.
        confidence: Required probability, strictly between 0.5 and one.

    Returns:
        Total observations needed, or None unless the Sharpe is positive.

    Raises:
        ValueError: For an invalid confidence or too few returns.
    """
    if not _D("0.5") < confidence < 1:
        raise ValueError("Expected confidence strictly between 0.5 and one")
    if len(returns) < 4:
        raise ValueError("Expected at least four returns")
    sharpe = sharpe_from_returns(returns, periods_per_year=1)
    if sharpe <= 0:
        return None
    variance = _variance_factor(sharpe, *metrics.population_moments(returns))
    margin = _distributions.inverse_normal(confidence) * variance.sqrt()
    root = (margin + expected_max_sharpe(n_trials)) / sharpe
    return max(4, math.ceil(root**2) + 1)


def _autocorrelations(
    returns: abc.Sequence[_D],
) -> abc.Callable[[int], _D] | None:
    """Uses the full sum of squared deviations to normalize every lag."""
    if len(returns) < 4 or min(returns) == max(returns):
        return None
    mean = sum(returns, _D(0)) / len(returns)
    values = [x - mean for x in returns]
    total = sum(x**2 for x in values)

    def rho(lag: int) -> _D:
        """Returns the sample autocorrelation at a nonnegative lag."""
        return (
            sum(values[i] * values[i - lag] for i in range(lag, len(values)))
            / total
        )

    return rho


def serial_autocorr_ess(returns: abc.Sequence[_D]) -> _D | None:
    """Estimates effective size from consecutive positive autocorrelations.

    Stop at the first nonpositive lag or one quarter of the series length
    to limit the influence of noisy estimates at long lags.

    Args:
        returns: Chronological simple returns.

    Returns:
        Effective count or None for a short or constant sample.
    """
    rho = _autocorrelations(returns)
    if rho is None:
        return None
    tau = _D(1)
    for lag in range(1, len(returns) // 4 + 1):
        correlation = rho(lag)
        if correlation <= 0:
            break
        tau += 2 * correlation
    return max(_D(1), len(returns) / tau)


def periodicity_robust_tau(returns: abc.Sequence[_D]) -> _D | None:
    """Estimates correlation time with Geyer's initial monotone sequence.

    Pair adjacent lags so a single negative correlation does not end the
    sum prematurely. Cap each pair by its predecessor and stop at the first
    nonpositive pair or halfway through the series.

    Args:
        returns: Chronological simple returns.

    Returns:
        Integrated autocorrelation time, floored at one. Short or constant
        samples return None.
    """
    rho = _autocorrelations(returns)
    if rho is None:
        return None
    total, previous = _D(0), _D(2)
    for odd in range(1, len(returns) // 2 + 1, 2):
        pair = min(previous, rho(odd - 1) + rho(odd))
        if pair <= 0:
            break
        total += pair
        previous = pair
    # Doubling counts both lag directions. Lag zero contributes only once.
    return max(_D(1), 2 * total - 1)


def kish_deff_ess_candidate(
    position_returns: abc.Sequence[_D],
    *,
    axis_keys: abc.Mapping[str, abc.Sequence[abc.Hashable]],
) -> _D:
    """Adjusts the observation count for clustered returns.

    Args:
        position_returns: Returns to cluster.
        axis_keys: One sequence of cluster labels per grouping variable.

    Returns:
        Effective count using the largest estimated design effect.

    Raises:
        ValueError: If cluster labels do not align with returns.
    """
    return ess.kish_ess_deff(position_returns, axis_keys=axis_keys)


def combined_ess(n: int, *, candidates: abc.Sequence[_D | None]) -> _D | None:
    """Combines available effective sample size estimates conservatively.

    Args:
        n: Observation count.
        candidates: Optional effective counts from different estimators.

    Returns:
        Minimum available estimate bounded by one and n, or None if missing.
    """
    present = [x for x in candidates if x is not None]
    if not present or n < 1:
        return None
    return min(_D(n), max(_D(1), min(present)))


def intraday_dsr(
    position_returns: abc.Sequence[_D],
    *,
    n_trials: int,
    kish_ess: _D | None,
    uniqueness_ess: _D | None,
) -> _D:
    """Computes DSR with adjustments for serial dependence and overlap.

    The three estimates can reflect the same dependence. Taking the
    smallest effective count avoids multiplying overlapping penalties.

    Args:
        position_returns: Chronological simple returns.
        n_trials: Independent candidate count.
        kish_ess: Effective count from clustering.
        uniqueness_ess: Effective count from observation overlap.

    Returns:
        DSR using the smallest of the three effective counts.

    Raises:
        ValueError: If the sample cannot support all three adjustments or
            the trial count is invalid.
    """
    tau = periodicity_robust_tau(position_returns)
    if tau is None or kish_ess is None or uniqueness_ess is None:
        raise ValueError("All three effective sample size estimates are needed")
    count = len(position_returns)
    effective = combined_ess(
        count, candidates=(count / tau, kish_ess, uniqueness_ess)
    )
    return compute_dsr(position_returns, n_trials=n_trials, n_eff=effective)
