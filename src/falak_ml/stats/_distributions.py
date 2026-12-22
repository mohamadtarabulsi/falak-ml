# SPDX-License-Identifier: SUL-1.0
"""Decimal probability kernels for Sharpe and cluster corrections."""

import decimal

_D = decimal.Decimal
_PI = _D("3.141592653589793238462643383279502884197169399375105820974944")
_HALF = _D("0.5")


def _density(z: decimal.Decimal) -> decimal.Decimal:
    return (-z * z / 2).exp() / (2 * _PI).sqrt()


def _cdf(z: decimal.Decimal) -> decimal.Decimal:
    if z < -6:
        # Laplace's continued fraction avoids subtracting nearly equal terms.
        tail = _D(0)
        for index in range(3 * decimal.getcontext().prec, 0, -1):
            tail = index / (tail - z)
        return _density(z) / (tail - z)
    if z > 6:
        return 1 - _cdf(-z)
    term = total = z
    odd = 3
    while term:
        term *= z * z / odd
        if total + term == total:
            break
        total += term
        odd += 2
    return _HALF + total * _density(z)


def normal_cdf(z: decimal.Decimal) -> decimal.Decimal:
    """Evaluates the standard normal distribution function.

    Args:
        z: Standardized observation.

    Returns:
        Probability of a draw at most z.

    Raises:
        ValueError: If z is nonfinite.
    """
    if not z.is_finite():
        raise ValueError("A normal score must be finite")
    # Near z = -6 the central series cancels about nine decimal places
    # against 1/2. Keep guard digits until rounding in the caller's context.
    with decimal.localcontext() as context:
        context.prec += 12
        result = _cdf(z)
    return +result


def inverse_normal(p: decimal.Decimal) -> decimal.Decimal:
    """Solves for a normal quantile by Newton iteration in the smaller tail.

    Args:
        p: Probability strictly between zero and one.

    Returns:
        The corresponding standard normal quantile.

    Raises:
        ValueError: If p is outside the open unit interval.
        ArithmeticError: If the iteration does not converge.
    """
    if not p.is_finite() or not 0 < p < 1:
        raise ValueError("Probability outside (0, 1)")
    if p == _HALF:
        return _D(0)
    with decimal.localcontext() as context:
        tolerance = _D(1).scaleb(-context.prec - 1)
        context.prec += 12
        tail = min(p, 1 - p)
        radius = (-2 * tail.ln()).sqrt()
        z = (radius * (2 * _PI).sqrt()).ln() / radius - radius
        for _ in range(context.prec):
            step = (_cdf(z) - tail) / _density(z)
            z -= step
            if abs(step) < tolerance:
                break
        else:
            raise ArithmeticError("Normal quantile did not converge")
    return +z if p < _HALF else -z


def _owen_t(z: decimal.Decimal, slope: decimal.Decimal) -> decimal.Decimal:
    # Owen's reciprocal identity reduces the integral to a slope at most 1.
    if slope > 1:
        first, second = _cdf(-z), _cdf(-z * slope)
        return (
            (first + second) / 2
            - first * second
            - _owen_t(z * slope, 1 / slope)
        )
    if slope == 0:
        return _D(0)
    h = z * z / 2
    exponent = h * slope**2
    if exponent > (decimal.getcontext().prec + 2) * _D(10).ln():
        # The remaining integral to infinite slope is below working precision.
        return _cdf(-z) / 2
    # Substitute t = slope * u, expand the integrand in powers of 1 - u²,
    # then integrate term by term. All terms are positive even in the tails.
    ratio = slope**2 / (1 + slope**2)
    coefficient = term = integral = total = _D(1)
    index = 0
    while True:
        index += 1
        term *= exponent / index
        coefficient = term + ratio * coefficient
        integral *= _D(2 * index) / (2 * index + 1)
        update = coefficient * integral
        if total + update == total:
            break
        total += update
    return slope * (-h - exponent).exp() * total / (2 * _PI * (1 + slope**2))


def orthant(z: decimal.Decimal, rho: decimal.Decimal) -> decimal.Decimal:
    """Computes a bivariate normal diagonal probability with Owen's T.

    Args:
        z: Common threshold for both standard normal coordinates.
        rho: Latent correlation in (-1, 1].

    Returns:
        Probability that both coordinates are at most z.

    Raises:
        ValueError: For an invalid threshold or correlation.
    """
    if not z.is_finite() or not rho.is_finite() or not -1 < rho <= 1:
        raise ValueError("Nonfinite threshold or correlation outside (-1, 1]")
    with decimal.localcontext() as context:
        context.prec += 12
        marginal = _cdf(z)
        if rho == 0:
            joint = marginal**2
        else:
            slope = ((1 - rho) / (1 + rho)).sqrt()
            joint = marginal - 2 * _owen_t(abs(z), slope)
        result = max(_D(0), min(marginal, joint))
    return +result


def latent_correlation(icc: decimal.Decimal) -> decimal.Decimal:
    """Converts median indicator correlation to Gaussian correlation.

    Args:
        icc: Median indicator correlation in the closed unit interval.

    Returns:
        Sine of pi times half the indicator correlation.
    """
    # Invert the Gaussian median identity ICC = 2 * arcsin(rho) / pi.
    angle = icc * _PI / 2
    total = term = angle
    index = 2
    while term:
        term *= -(angle * angle) / (index * (index + 1))
        if total + term == total:
            break
        total += term
        index += 2
    return min(_D(1), total)


def _beta(first: int, second: int) -> decimal.Decimal:
    # B(first/2, second/2) from integer and half-integer recurrence relations.
    a = _D(1) if first % 2 == 0 else _HALF
    b = _D(1) if second % 2 == 0 else _HALF
    value = _PI if a == b == _HALF else 1 / (a * b)
    while 2 * b < second:
        value *= b / (a + b)
        b += 1
    while 2 * a < first:
        value *= a / (a + b)
        a += 1
    return value


def _regularized_beta(
    x: decimal.Decimal,
    a: decimal.Decimal,
    b: decimal.Decimal,
    norm: decimal.Decimal,
) -> decimal.Decimal:
    # The transformed hypergeometric series has only positive terms.
    total = term = _D(1)
    index = 0
    while term:
        term *= x * (a + b + index) / (a + index + 1)
        if total + term == total:
            break
        total += term
        index += 1
    return x**a * (1 - x) ** b * total / (a * norm)


def f_lower_decile(first: int, second: int) -> decimal.Decimal:
    """Inverts the F CDF for the one-sided 90 percent ICC upper bound.

    Args:
        first: Between-cluster degrees of freedom.
        second: Within-cluster degrees of freedom.

    Returns:
        The tenth percentile of the F distribution.
    """
    with decimal.localcontext() as context:
        context.prec += 6
        a, b = _D(first) / 2, _D(second) / 2
        norm = _beta(first, second)
        # For positive integer degrees of freedom the tenth percentile
        # lies below one. Four bisections per decimal digit give headroom.
        low, high = _D(0), _D(1)
        for _ in range(4 * context.prec):
            mid = (low + high) / 2
            if mid in (low, high):
                break
            x = a * mid / (a * mid + b)
            if _regularized_beta(x, a, b, norm) < _D("0.1"):
                low = mid
            else:
                high = mid
    return +low
