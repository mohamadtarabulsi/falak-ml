# SPDX-License-Identifier: SUL-1.0
"""Mondrian conformal predictive systems from held-out signed residuals.

Use a regressor trained independently of the calibration observations. All
seven quantiles and the randomized CDF share the same sorted sample per group.
Coverage relies on exchangeability within groups, including any normalization.
"""

import abc
import bisect
import collections
import collections.abc
import copy
import dataclasses
import decimal
import math
import typing

from falak_ml.conformal import quantile_levels

_Row = collections.abc.Sequence[float]
_Rows = collections.abc.Sequence[_Row]
_Bin = collections.abc.Callable[[_Row], int]
_LEVELS = quantile_levels.QUANTILE_LEVELS
PER_BIN_FLOOR = math.ceil(1 / min(_LEVELS[0], 1 - _LEVELS[-1]))


class Regressor(typing.Protocol):
    """A prefit scalar regressor operating on a batch of rows."""

    @abc.abstractmethod
    def predict(self, rows: _Rows) -> _Row:
        """Predicts a location for each observation.

        Args:
            rows: Feature vectors in calibration order.

        Returns:
            One finite location per row.
        """


def marginal_bin(row: _Row) -> int:
    """Pools every observation in the same group.

    Args:
        row: Unused feature vector.

    Returns:
        Group zero.
    """
    del row
    return 0


@dataclasses.dataclass(frozen=True)
class ColumnBin:
    """Selects an integer group from a categorical feature column.

    Attributes:
        index: Zero-based feature index.
    """

    index: int

    def __call__(self, row: _Row) -> int:
        """Reads the integer group for one observation.

        Args:
            row: Feature vector containing the group column.

        Returns:
            Group identifier.

        Raises:
            ValueError: Missing column or nonintegral value.
        """
        if self.index < 0 or self.index >= len(row):
            raise ValueError("Missing group column")
        value = float(row[self.index])
        if not value.is_integer():
            raise ValueError("Expected an integer group")
        return int(value)


def choose_binning(rows: _Rows, index: int | None) -> _Bin:
    """Selects group calibration only if both tails resolve in every group.

    Pooling changes the population covered by the prediction interval.
    Evaluate pooled coverage over the entire population.

    Args:
        rows: Calibration features, without targets.
        index: Optional categorical column.

    Returns:
        Column binning when at least two groups have enough observations
        and none is sparse. Otherwise returns marginal binning.

    Raises:
        ValueError: A group is missing or nonintegral.
    """
    if index is None:
        return marginal_bin
    candidate = ColumnBin(index)
    counts = collections.Counter(candidate(row) for row in rows)
    if len(counts) < 2 or min(counts.values()) < PER_BIN_FLOOR:
        return marginal_bin
    return candidate


@dataclasses.dataclass(frozen=True)
class Calibration:
    """Summary of a single calibration sample.

    Attributes:
        n_calibration_rows: Number of observations.
        bin_counts: Counts by group.
        normalized: Whether the residuals were divided by individual scales.
    """

    n_calibration_rows: int
    bin_counts: dict[int, int]
    normalized: bool


def _finite(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite number")
    return number


def _scale(value: float | None, normalized: bool) -> float:
    if (value is not None) != normalized:
        raise ValueError("Scales must match the calibration mode")
    if value is None:
        return 1.0
    scale = _finite(value)
    if scale <= 0:
        raise ValueError("Scales must be positive")
    return scale


def _order_indices(size: int) -> tuple[int, ...]:
    # Round both tails outward. For each tail, at most its nominal share
    # of the n + 1 possible ranks can fall strictly beyond the endpoint.
    return tuple(
        (math.floor if level <= decimal.Decimal("0.5") else math.ceil)(
            (size + 1) * level
        )
        - 1
        for level in _LEVELS
    )


@dataclasses.dataclass
class MondrianCPS:
    """Calibrates group-specific predictive distributions for a fixed model.

    Attributes:
        base_regressor: Fitted location model.
        bin_fn: Fixed group assignment that uses only available features.
        min_calibration_size: Minimum total calibration count.
    """

    base_regressor: Regressor
    bin_fn: _Bin = marginal_bin
    min_calibration_size: int = 200
    _residuals: dict[int, tuple[float, ...]] = dataclasses.field(
        default_factory=dict, init=False, repr=False
    )
    _normalized: bool = dataclasses.field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.min_calibration_size < 1:
            raise ValueError("Minimum calibration size must be positive")

    @property
    def fitted(self) -> bool:
        """Whether calibration has completed."""
        return bool(self._residuals)

    @property
    def calibration(self) -> Calibration:
        """Current group sizes and scaling mode, empty before calibration."""
        counts = {key: len(values) for key, values in self._residuals.items()}
        return Calibration(sum(counts.values()), counts, self._normalized)

    def calibrate(
        self, features: _Rows, targets: _Row, *, sigmas: _Row | None = None
    ) -> Calibration:
        """Fits one distribution of signed residuals per group.

        Args:
            features: Held-out feature rows.
            targets: Observed outcomes.
            sigmas: Optional positive scales computed without those outcomes.

        Returns:
            Counts and normalization mode.

        Raises:
            ValueError: Too few rows, mismatched lengths, nonfinite residuals
                or invalid scales.
        """
        size = len(features)
        if size < self.min_calibration_size:
            raise ValueError("Insufficient calibration sample")
        predictions = self.base_regressor.predict(features)
        scales = sigmas if sigmas is not None else [1.0] * size
        groups: dict[int, list[float]] = {}
        for row, target, point, sigma in zip(
            features, targets, predictions, scales, strict=True
        ):
            residual = (_finite(target) - _finite(point)) / _scale(sigma, True)
            groups.setdefault(self.bin_fn(row), []).append(_finite(residual))
        self._residuals = {
            key: tuple(sorted(values)) for key, values in groups.items()
        }
        self._normalized = sigmas is not None
        return self.calibration

    def with_location(self, base_regressor: Regressor) -> typing.Self:
        """Creates a view with the same residuals and a new location model.

        The replacement must preserve the distribution of signed residuals
        within each group for the original coverage argument to apply.

        Args:
            base_regressor: A compatible replacement for the original model.

        Returns:
            A predictor sharing the original calibration sample.

        Raises:
            RuntimeError: The predictor has not been calibrated.
        """
        self._check_fitted()
        view = copy.copy(self)
        view.base_regressor = base_regressor
        return view

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Call calibrate first")

    def _quantiles(
        self, row: _Row, point: float, sigma: float | None
    ) -> list[float] | None:
        location = _finite(point)
        scale = _scale(sigma, self._normalized)
        values = self._residuals.get(self.bin_fn(row), ())
        if len(values) < PER_BIN_FLOOR:
            return None
        estimates = [
            _finite(location + scale * values[index])
            for index in _order_indices(len(values))
        ]
        return estimates if estimates[0] < estimates[-1] else None

    def predict_grid(
        self, row: _Row, *, sigma: float | None = None
    ) -> dict[decimal.Decimal, decimal.Decimal] | None:
        """Reads all seven quantiles using outward finite-sample ranks.

        Args:
            row: Feature vector.
            sigma: Positive scale if calibration used scales.

        Returns:
            A Decimal grid, or None if the group is unseen, too small or
            its outer quantiles coincide.

        Raises:
            RuntimeError: Calibration is missing.
            ValueError: Invalid model output or scale.
        """
        self._check_fitted()
        (point,) = self.base_regressor.predict([row])
        values = self._quantiles(row, point, sigma)
        if values is None:
            return None
        return {
            level: decimal.Decimal(str(value))
            for level, value in zip(_LEVELS, values, strict=True)
        }

    def predict_quantile_rows(
        self, feature_rows: _Rows, *, sigmas: _Row | None = None
    ) -> list[list[float]]:
        """Reads grids in a batch, preserving input row order.

        Args:
            feature_rows: Feature vectors.
            sigmas: Scales in the same order if used at calibration.

        Returns:
            Quantiles in increasing probability order for each observation.

        Raises:
            RuntimeError: Calibration is missing.
            ValueError: Any row lacks a usable grid or a matching scale.
        """
        self._check_fitted()
        points = self.base_regressor.predict(feature_rows)
        scales = sigmas if sigmas is not None else [None] * len(feature_rows)
        result = []
        for row, point, sigma in zip(feature_rows, points, scales, strict=True):
            values = self._quantiles(row, point, sigma)
            if values is None:
                raise ValueError("A row has no usable calibration grid")
            result.append(values)
        return result

    def predict_cdf(
        self,
        row: _Row,
        outcome: float,
        *,
        uniform: float,
        sigma: float | None = None,
    ) -> float:
        """Evaluates the randomized conformal CDF including ties.

        Args:
            row: Feature vector.
            outcome: Value to evaluate.
            uniform: Independent uniform draw in [0, 1], fixed across the CDF.
            sigma: Positive scale if calibration used scales.

        Returns:
            Fraction of the augmented sample below the query, plus the
            given uniform fraction of its tied mass, including the query.

        Raises:
            RuntimeError: Calibration is missing.
            ValueError: Unseen group, bad scale, draw, outcome or prediction.
        """
        self._check_fitted()
        if not 0 <= uniform <= 1:
            raise ValueError("Expected a draw in [0, 1]")
        values = self._residuals.get(self.bin_fn(row))
        if not values:
            raise ValueError("Unseen group")
        (point,) = self.base_regressor.predict([row])
        difference = _finite(outcome) - _finite(point)
        score = _finite(difference / _scale(sigma, self._normalized))
        below = bisect.bisect_left(values, score)
        tied = bisect.bisect_right(values, score) - below
        return (below + uniform * (1 + tied)) / (len(values) + 1)
