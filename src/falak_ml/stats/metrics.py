# SPDX-License-Identifier: SUL-1.0
"""Return and equity-curve summaries with explicit timing conventions."""

from collections import abc
import decimal

_D = decimal.Decimal


def _mean_sd(returns: abc.Sequence[_D]) -> tuple[_D, _D]:
    mean = sum(returns, _D(0)) / len(returns)
    variance = sum((x - mean) ** 2 for x in returns) / (len(returns) - 1)
    return mean, variance.sqrt()


def sharpe_from_returns(
    returns: abc.Sequence[_D],
    *,
    risk_free_rate: _D = _D(0),
    periods_per_year: int | _D = 252,
) -> _D:
    """Computes annualized Sharpe with the sample standard deviation.

    Args:
        returns: Simple returns over equal periods.
        risk_free_rate: Annual simple risk-free rate.
        periods_per_year: Observations per year. Use one for per-period Sharpe.

    Returns:
        Annualized ratio, or zero for fewer than two values or a flat series.

    Raises:
        ValueError: If the annualization factor is nonpositive.
    """
    periods = _D(periods_per_year)
    if periods <= 0:
        raise ValueError("Expected a positive number of periods per year")
    if len(returns) < 2 or min(returns) == max(returns):
        return _D(0)
    mean, sd = _mean_sd(returns)
    return (mean - risk_free_rate / periods) * periods.sqrt() / sd


def defined_sharpe(
    returns: abc.Sequence[_D],
    *,
    periods_per_year: int | _D = 252,
) -> _D | None:
    """Computes Sharpe only for finite, sufficiently dispersed observations.

    Args:
        returns: Simple returns over equal periods.
        periods_per_year: Observations per year.

    Returns:
        Sharpe, or None for short, nonfinite or effectively flat inputs.

    Raises:
        ValueError: If the annualization factor is nonpositive.
    """
    if len(returns) < 2 or not all(x.is_finite() for x in returns):
        return None
    _, sd = _mean_sd(returns)
    # A relative threshold treats fractional and percentage returns alike.
    if sd <= max(map(abs, returns)) * _D("1e-20"):
        return None
    return sharpe_from_returns(returns, periods_per_year=periods_per_year)


def population_moments(returns: abc.Sequence[_D]) -> tuple[_D, _D]:
    """Computes population skewness and Pearson kurtosis.

    Args:
        returns: Simple returns.

    Returns:
        Skewness defaults to zero below three observations and kurtosis
        defaults to three below four. Flat samples use both defaults.
    """
    count = len(returns)
    if count < 3 or min(returns) == max(returns):
        return _D(0), _D(3)
    mean = sum(returns, _D(0)) / count
    centered = [x - mean for x in returns]
    variance = sum(x**2 for x in centered) / count
    skew = sum(x**3 for x in centered) / count / variance.sqrt() ** 3
    kurtosis = (
        sum(x**4 for x in centered) / count / variance**2
        if count >= 4
        else _D(3)
    )
    return skew, kurtosis


def max_drawdown(equity_curve: abc.Sequence[_D]) -> _D:
    """Finds the deepest peak-to-trough loss.

    Args:
        equity_curve: Equity values in time order.

    Returns:
        Signed loss fraction, zero for an empty curve or minus one if
        equity starts at a nonpositive level.
    """
    if not equity_curve:
        return _D(0)
    peak, worst = equity_curve[0], _D(0)
    if peak <= 0:
        return _D(-1)
    for value in equity_curve:
        peak = max(peak, value)
        worst = min(worst, (value - peak) / peak)
    return worst


def calmar_from_curve(
    first_equity: _D,
    last_equity: _D,
    span_days: int | _D,
    max_drawdown_pct: _D,
    *,
    min_span_days: int | _D,
    annualization_days: int | _D = 365,
) -> _D | None:
    """Divides annualized compounded growth by absolute drawdown.

    Args:
        first_equity: Starting value.
        last_equity: Ending value.
        span_days: Elapsed days.
        max_drawdown_pct: Signed drawdown fraction, e.g. -0.2.
        min_span_days: Minimum sample duration. Zero disables the limit.
        annualization_days: Days in the chosen year convention.

    Returns:
        Calmar ratio, None below the duration limit, or zero for nonpositive
        equity, nonpositive duration, or a curve with no loss.
    """
    if first_equity <= 0 or span_days <= 0 or max_drawdown_pct >= 0:
        return _D(0)
    if span_days < min_span_days:
        return None
    growth = last_equity / first_equity
    if growth <= 0:
        return _D(0)
    return (growth ** (_D(annualization_days) / span_days) - 1) / abs(
        max_drawdown_pct
    )
