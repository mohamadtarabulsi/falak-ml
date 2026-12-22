# SPDX-License-Identifier: SUL-1.0
"""Decimal adaptive conformal inference with optional PID feedback.

The integral term is the Gibbs and Candès update. Proportional and derivative
terms are optional. The level may leave the range from zero to one. At or below
zero only an infinite range is wide enough. This is what keeps the long-run
share of misses at the target when the data keep drifting, so the level is
clipped only on request.
"""

import collections
import collections.abc
import dataclasses
import decimal
import math
import numbers
import typing

Number = decimal.Decimal | int | float | str
_ZERO = decimal.Decimal(0)
_ONE = decimal.Decimal(1)


def as_decimal(value: Number) -> decimal.Decimal:
    """Converts finite numeric inputs through their decimal representation.

    Args:
        value: Number or numeric string.

    Returns:
        Finite Decimal.

    Raises:
        TypeError: The input is a boolean or unsupported type.
        ValueError: The value is malformed or non-finite.
    """
    if isinstance(value, bool) or not isinstance(
        value, (decimal.Decimal, numbers.Real, str)
    ):
        raise TypeError("Expected a numeric value or numeric string")
    try:
        result = decimal.Decimal(str(value))
    except decimal.InvalidOperation as exc:
        raise ValueError("Invalid numeric value") from exc
    if not result.is_finite():
        raise ValueError("Expected a finite value")
    return result


def _check_window(length: int) -> None:
    """Checks the number of recent errors that the integral term adds up."""
    if isinstance(length, bool) or not isinstance(length, int):
        raise TypeError("Window length must be an integer")
    if length < 1:
        raise ValueError("Window length must be positive")


@dataclasses.dataclass(frozen=True)
class ACIState:
    """Feedback state for resuming the same controller configuration.

    Attributes:
        alpha: Current miscoverage level.
        integral: Accumulated integral component.
        previous_error: Most recent coverage error, if any.
        errors: Errors retained for a bounded integral window.
        n_updates: Number of feedback observations.
    """

    alpha: decimal.Decimal
    integral: decimal.Decimal
    previous_error: decimal.Decimal | None
    errors: tuple[decimal.Decimal, ...]
    n_updates: int


@dataclasses.dataclass
class OnlineACI:
    """Updates miscoverage after observing outcomes of past forecasts.

    Pass the level to a range with threshold. It returns infinity when the
    level is zero or less, and a range that holds nothing at one or more.

    Attributes:
        target_coverage: Desired fraction of outcomes in the prediction set.
        gamma: Positive integral gain.
        k_p: Nonnegative proportional gain.
        k_d: Nonnegative derivative gain.
        integral_window: Optional length of the rolling error sum.
        alpha_lower: Optional lower bound for miscoverage. A bound keeps
            ranges finite, but too many outcomes then miss them for as long
            as the data drift.
        alpha_upper: Optional upper bound for miscoverage.
        aci_alpha: Level for the next forecast, without bounds at or beyond
            zero and one after a run of misses or hits.
        n_updates: Number of feedback observations since reset.
    """

    target_coverage: decimal.Decimal = decimal.Decimal("0.9")
    gamma: decimal.Decimal = decimal.Decimal("0.005")
    k_p: decimal.Decimal = _ZERO
    k_d: decimal.Decimal = _ZERO
    integral_window: int | None = None
    alpha_lower: decimal.Decimal | None = None
    alpha_upper: decimal.Decimal | None = None
    aci_alpha: decimal.Decimal = dataclasses.field(init=False)
    n_updates: int = dataclasses.field(init=False)
    _integral: decimal.Decimal = dataclasses.field(init=False, repr=False)
    _previous: decimal.Decimal | None = dataclasses.field(
        init=False, repr=False
    )
    _errors: collections.deque[decimal.Decimal] = dataclasses.field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.target_coverage = as_decimal(self.target_coverage)
        self.gamma = as_decimal(self.gamma)
        self.k_p = as_decimal(self.k_p)
        self.k_d = as_decimal(self.k_d)
        if self.alpha_lower is not None:
            self.alpha_lower = as_decimal(self.alpha_lower)
        if self.alpha_upper is not None:
            self.alpha_upper = as_decimal(self.alpha_upper)
        if not 0 < self.target_coverage < 1:
            raise ValueError("Coverage must be in (0, 1)")
        low, high = self._bounds()
        if not 0 <= low < high <= 1:
            raise ValueError("Invalid miscoverage bounds")
        if self.gamma <= 0 or min(self.k_p, self.k_d) < 0:
            raise ValueError("Invalid gains")
        if self.integral_window is not None:
            _check_window(self.integral_window)
        self.reset()

    @classmethod
    def pid(
        cls,
        target_coverage: Number = "0.9",
        *,
        k_i: Number = "0.006",
        k_p: Number = "0.06",
        k_d: Number = "0.05",
        integral_window: int | None = None,
    ) -> typing.Self:
        """Builds a controller with configurable PID gains.

        Args:
            target_coverage: Desired coverage rate.
            k_i: Integral gain.
            k_p: Proportional gain.
            k_d: Derivative gain.
            integral_window: Optional rolling integral length.

        Returns:
            Controller initialized at nominal miscoverage.

        Raises:
            ValueError: Invalid coverage, gain or window length.
            TypeError: Invalid argument type.
        """
        return cls(
            as_decimal(target_coverage),
            as_decimal(k_i),
            as_decimal(k_p),
            as_decimal(k_d),
            integral_window,
        )

    def _bounds(self) -> tuple[decimal.Decimal, decimal.Decimal]:
        """Returns the bounds, or zero and one where none was set."""
        low, high = self.alpha_lower, self.alpha_upper
        return _ZERO if low is None else low, _ONE if high is None else high

    def _clip(self, value: decimal.Decimal) -> decimal.Decimal:
        """Applies the bounds that were set. By default there are none."""
        if self.alpha_lower is not None:
            value = max(self.alpha_lower, value)
        if self.alpha_upper is not None:
            value = min(self.alpha_upper, value)
        return value

    def threshold(
        self, scores: collections.abc.Sequence[decimal.Decimal]
    ) -> decimal.Decimal:
        """Returns the score that the next outcome should stay within.

        Args:
            scores: Past scores in ascending order, such as absolute errors.

        Returns:
            The conformal order statistic at the current level. Infinity if
            the level is zero or less or there are too few scores, and minus
            infinity if the level is one or more.
        """
        rank = math.ceil((len(scores) + 1) * (_ONE - self.aci_alpha))
        if rank > len(scores):
            return decimal.Decimal("Infinity")
        return scores[rank - 1] if rank > 0 else decimal.Decimal("-Infinity")

    def reset(self) -> None:
        """Clears feedback and starts from nominal miscoverage."""
        self._integral = self._clip(_ONE - self.target_coverage)
        self.aci_alpha = self._integral
        self._previous = None
        self._errors = collections.deque(maxlen=self.integral_window)
        self.n_updates = 0

    def update(self, observed_coverage: Number) -> decimal.Decimal:
        """Adjusts the next forecast from a resolved forecast or batch.

        Args:
            observed_coverage: Hit indicator or fraction covered in [0, 1].

        Returns:
            Miscoverage level for the next forecast. It can leave the range
            from zero to one unless bounds were set.

        Raises:
            ValueError: Coverage is non-finite or outside [0, 1].
            TypeError: Coverage is not numeric.
        """
        coverage = as_decimal(observed_coverage)
        if not 0 <= coverage <= 1:
            raise ValueError("Observed coverage must be in [0, 1]")
        error = coverage - self.target_coverage
        if self.integral_window is None:
            self._integral = self._clip(self._integral + self.gamma * error)
        else:
            self._errors.append(error)
            nominal = self._clip(_ONE - self.target_coverage)
            self._integral = self._clip(
                nominal + self.gamma * sum(self._errors, _ZERO)
            )
        change = _ZERO if self._previous is None else error - self._previous
        self.aci_alpha = self._clip(
            self._integral + self.k_p * error + self.k_d * change
        )
        self._previous = error
        self.n_updates += 1
        return self.aci_alpha

    def snapshot(self) -> ACIState:
        """Captures the current feedback state.

        Returns:
            An immutable state suitable for restoration.
        """
        return ACIState(
            self.aci_alpha,
            self._integral,
            self._previous,
            tuple(self._errors),
            self.n_updates,
        )

    def restore_state(self, state: ACIState) -> None:
        """Restores previous feedback, within any bounds set here.

        Args:
            state: Snapshot from a controller with matching configuration.

        Raises:
            ValueError: Invalid counts, window length or history.
            TypeError: A saved numeric value has an unsupported type.
        """
        count = state.n_updates
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Invalid update count")
        if len(state.errors) != min(self.integral_window or 0, count):
            raise ValueError("Inconsistent error history")
        if (state.previous_error is None) != (count == 0):
            raise ValueError("Missing or unexpected previous error")
        previous = state.previous_error
        errors = tuple(as_decimal(value) for value in state.errors)
        if previous is not None:
            previous = as_decimal(previous)
            if errors and previous != errors[-1]:
                raise ValueError("Inconsistent previous error")
            if any(
                not 0 <= self.target_coverage + value <= 1
                for value in (*errors, previous)
            ):
                raise ValueError("Invalid error")
        alpha = self._clip(as_decimal(state.alpha))
        integral = self._clip(as_decimal(state.integral))
        self.aci_alpha = alpha
        self._integral = integral
        self._previous = previous
        self._errors = collections.deque(errors, maxlen=self.integral_window)
        self.n_updates = count
