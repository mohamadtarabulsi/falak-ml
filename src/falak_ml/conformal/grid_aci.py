# SPDX-License-Identifier: SUL-1.0
"""Independent tail feedback and monotone interpolation on probability grids."""

import bisect
import collections.abc
import dataclasses
import decimal

from falak_ml.conformal import online_aci
from falak_ml.conformal import quantile_levels

_HALF = decimal.Decimal("0.5")
_EPSILON = decimal.Decimal("0.001")


def _interpolate(
    levels: tuple[decimal.Decimal, ...],
    values: list[decimal.Decimal],
    level: decimal.Decimal,
) -> decimal.Decimal:
    if len(levels) == 1:
        return values[0]
    # Use the nearest segment for extrapolation beyond either extreme.
    right = min(len(levels) - 1, max(1, bisect.bisect_left(levels, level)))
    left = right - 1
    weight = (level - levels[left]) / (levels[right] - levels[left])
    return values[left] + weight * (values[right] - values[left])


@dataclasses.dataclass
class QuantileGridACI:
    """Adapts one-sided quantile levels from previously issued grids.

    Attributes:
        levels: Increasing nominal levels.
        gamma: Integral gain for all controllers.
        k_p: Proportional gain.
        k_d: Derivative gain.
        max_level_shift: Bound on displacement from each nominal probability.
        n_outcomes: Number of outcomes with at least one resolved level.
    """

    levels: tuple[decimal.Decimal, ...] = quantile_levels.QUANTILE_LEVELS
    gamma: decimal.Decimal = decimal.Decimal("0.005")
    k_p: decimal.Decimal = decimal.Decimal(0)
    k_d: decimal.Decimal = decimal.Decimal(0)
    max_level_shift: decimal.Decimal = decimal.Decimal("0.05")
    n_outcomes: int = dataclasses.field(init=False, default=0)
    _controllers: dict[decimal.Decimal, online_aci.OnlineACI] = (
        dataclasses.field(init=False, repr=False, default_factory=dict)
    )

    def __post_init__(self) -> None:
        self.levels = tuple(
            online_aci.as_decimal(level) for level in self.levels
        )
        self.max_level_shift = online_aci.as_decimal(self.max_level_shift)
        if not 0 < self.max_level_shift < _HALF:
            raise ValueError("Invalid maximum shift")
        if not self.levels or self.levels != tuple(sorted(set(self.levels))):
            raise ValueError("Expected strictly increasing levels")
        for level in self.levels:
            alpha = min(level, 1 - level)
            if alpha < _EPSILON:
                raise ValueError("Expected levels within [0.001, 0.999]")
            self._controllers[level] = online_aci.OnlineACI(
                target_coverage=1 - alpha,
                gamma=self.gamma,
                k_p=self.k_p,
                k_d=self.k_d,
                alpha_lower=max(_EPSILON, alpha - self.max_level_shift),
                alpha_upper=min(1 - _EPSILON, alpha + self.max_level_shift),
            )

    def update_from_outcome(
        self,
        realized_return: online_aci.Number,
        served_grid: quantile_levels.Grid,
    ) -> int:
        """Updates available levels after observing a realized outcome.

        Outcomes on a boundary count as covered. Below the median the
        outcome must meet or exceed the forecast. At and above the median
        it must be at or below the forecast.

        Args:
            realized_return: Resolved target.
            served_grid: Grid issued before the outcome was known. Missing
                levels are skipped.

        Returns:
            Number of updated controllers.

        Raises:
            ValueError: A supplied value is malformed or non-finite.
            TypeError: A supplied value has an unsupported type.
        """
        outcome = online_aci.as_decimal(realized_return)
        available = {
            level: online_aci.as_decimal(served_grid[level])
            for level in self.levels
            if level in served_grid
        }
        for level, estimate in available.items():
            covered = (
                outcome >= estimate if level < _HALF else outcome <= estimate
            )
            self._controllers[level].update(int(covered))
        if available:
            self.n_outcomes += 1
        return len(available)

    def effective_levels(self) -> dict[decimal.Decimal, decimal.Decimal]:
        """Reads the adjusted probabilities for all levels.

        Returns:
            Adjusted cumulative probabilities keyed by nominal level.
        """
        return {
            level: control.aci_alpha if level < _HALF else 1 - control.aci_alpha
            for level, control in self._controllers.items()
        }

    def adjust_grid(
        self, grid: quantile_levels.Grid
    ) -> dict[decimal.Decimal, decimal.Decimal]:
        """Interpolates adjusted quantiles and repairs any crossings by sorting.

        Outside the grid, use linear extrapolation along the nearest
        segment. A one-point grid stays constant.

        Args:
            grid: Complete monotone grid before adaptation.

        Returns:
            A new grid keyed by the nominal levels.

        Raises:
            ValueError: Invalid level set or crossed, non-finite quantiles.
            TypeError: A supplied value has an unsupported type.
        """
        if set(grid) != set(self.levels):
            raise ValueError("Expected all configured levels")
        values = [online_aci.as_decimal(grid[level]) for level in self.levels]
        if values != sorted(values):
            raise ValueError("Expected nondecreasing quantiles")
        adjusted = sorted(
            _interpolate(self.levels, values, probability)
            for probability in self.effective_levels().values()
        )
        return dict(zip(self.levels, adjusted, strict=True))

    def snapshot(self) -> dict[decimal.Decimal, online_aci.ACIState]:
        """Copies the feedback state of every controller.

        Returns:
            Independent states keyed by nominal level.
        """
        return {key: ctl.snapshot() for key, ctl in self._controllers.items()}

    def restore_state(
        self,
        snapshot: collections.abc.Mapping[decimal.Decimal, online_aci.ACIState],
        *,
        n_outcomes: int,
    ) -> None:
        """Restores all levels only if every saved state validates.

        Args:
            snapshot: Feedback state for the configured levels.
            n_outcomes: Number of resolved outcomes across all levels.

        Raises:
            TypeError: A saved value has an unsupported type.
            ValueError: Inconsistent levels, counts or feedback state.
        """
        if (
            snapshot.keys() != set(self.levels)
            or isinstance(n_outcomes, bool)
            or not isinstance(n_outcomes, int)
        ):
            raise ValueError("Inconsistent snapshot")
        counts = [state.n_updates for state in snapshot.values()]
        if not max(counts) <= n_outcomes <= sum(counts):
            raise ValueError("Inconsistent outcome count")
        restored = {}
        for level, control in self._controllers.items():
            restored[level] = dataclasses.replace(control)
            restored[level].restore_state(snapshot[level])
        self._controllers = restored
        self.n_outcomes = n_outcomes

    def reset(self) -> None:
        """Resets every level and its outcome count."""
        for controller in self._controllers.values():
            controller.reset()
        self.n_outcomes = 0
