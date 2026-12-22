# SPDX-License-Identifier: SUL-1.0
"""Rank, group isolation and scale tests for conformal predictive systems."""

import dataclasses
import decimal
import math

import pytest

from falak_ml.conformal import distribution_emit
from falak_ml.conformal import mondrian
from falak_ml.conformal import quantile_levels


@dataclasses.dataclass
class _Location:
    """Constant shift of the first feature with a prediction counter."""

    shift: float = 0
    calls: int = 0

    def predict(self, rows: list[list[float]]) -> list[float]:
        """Returns a known location from the first column.

        Args:
            rows: Input feature vectors.

        Returns:
            First column shifted by a constant.
        """
        self.calls += 1
        return [row[0] + self.shift for row in rows]


def test_single_calibration_all_levels() -> None:
    """Both groups and all levels share one regression calibration pass."""
    rows = [[10, 0]] * 100 + [[10, 1]] * 100
    base = _Location()
    model = mondrian.MondrianCPS(base, mondrian.choose_binning(rows, 1))
    result = model.calibrate(rows, range(10, 210))
    assert result == mondrian.Calibration(200, {0: 100, 1: 100}, False)
    assert base.calls == 1
    grid = model.predict_grid([0, 0])
    assert base.calls == 2
    assert tuple(grid) == quantile_levels.QUANTILE_LEVELS
    assert list(grid.values()) == [0, 4, 24, 49, 75, 95, 99]
    assert quantile_levels.central_band(grid) == (4, 95)
    assert model.predict_quantile_rows([[0, 1], [1, 0]]) == [
        [100, 104, 124, 149, 175, 195, 199],
        [1, 5, 25, 50, 76, 96, 100],
    ]
    assert model.predict_grid([0, 2]) is None
    with pytest.raises(ValueError):
        model.predict_quantile_rows([[0, 2]])


def test_finite_sample_tail_ranks() -> None:
    """Enumerates the test rank and measures both tails without simulation."""
    values = list(range(201))
    model = mondrian.MondrianCPS(_Location())
    below = [0] * 7
    above = [0] * 7
    for index, value in enumerate(values):
        model.calibrate([[0]] * 200, values[:index] + values[index + 1 :])
        for level, estimate in enumerate(model.predict_grid([0]).values()):
            below[level] += value < estimate
            above[level] += value > estimate
    for index, probability in enumerate(quantile_levels.QUANTILE_LEVELS):
        if probability <= decimal.Decimal(".5"):
            assert below[index] == math.floor(201 * probability)
        else:
            assert above[index] == math.floor(201 * (1 - probability))


def test_sparse_and_constant_groups() -> None:
    """Sparse groups require pooling in advance or return no grid."""
    rows = [[0]] * 99 + [[1]] * 101
    assert mondrian.choose_binning(rows, 0) is mondrian.marginal_bin
    assert mondrian.choose_binning(rows, None) is mondrian.marginal_bin
    model = mondrian.MondrianCPS(_Location(), mondrian.ColumnBin(0))
    model.calibrate(rows, [4] * 200)
    assert model.predict_grid([0]) is None
    assert model.predict_grid([1]) is None
    with pytest.raises(ValueError):
        model.predict_cdf([2], 0, uniform=0.2)


def test_randomized_cdf_handles_ties() -> None:
    """All tied observations share the same random fraction of rank mass."""
    model = mondrian.MondrianCPS(_Location(), min_calibration_size=4)
    model.calibrate([[1]] * 4, [1, 2, 2, 3])
    assert model.predict_cdf([1], 2, uniform=0.25) == (1 + 0.25 * 3) / 5
    assert model.predict_cdf([1], 4, uniform=1) == 1
    assert model.predict_cdf([1], 0, uniform=0) == 0
    with pytest.raises(ValueError):
        model.predict_cdf([1], 2, uniform=1.1)


def test_normalization_and_view() -> None:
    """The new location changes only the copy using the same residuals."""
    model = mondrian.MondrianCPS(_Location())
    model.calibrate([[0]] * 200, range(0, 400, 2), sigmas=[2] * 200)
    view = model.with_location(_Location(1))
    assert model.predict_grid([0], sigma=3)[decimal.Decimal(".5")] == 297
    assert view.predict_grid([0], sigma=3)[decimal.Decimal(".5")] == 298
    assert model.predict_cdf([0], 3, sigma=3, uniform=0) == 1 / 201
    with pytest.raises(ValueError):
        model.predict_grid([0])
    with pytest.raises(ValueError):
        model.predict_grid([0], sigma=0)


def test_bad_data() -> None:
    """Missing or invalid calibration data cannot create a fitted model."""
    model = mondrian.MondrianCPS(_Location())
    with pytest.raises(RuntimeError):
        model.predict_grid([0])
    with pytest.raises(ValueError):
        model.calibrate([[0]] * 199, range(199))
    with pytest.raises(ValueError):
        model.calibrate([[0]] * 200, range(199))
    with pytest.raises(ValueError):
        model.calibrate([[0]] * 200, [math.nan] * 200)
    with pytest.raises(ValueError):
        model.calibrate([[0]] * 200, range(200), sigmas=[1] * 199)
    with pytest.raises(ValueError):
        mondrian.choose_binning([[1.2]], 0)
    assert not model.fitted


def test_grid_validation() -> None:
    """Emission refuses incomplete, non-finite and crossed grids."""
    with pytest.raises(ValueError):
        quantile_levels.central_band({})
    levels = quantile_levels.QUANTILE_LEVELS
    for invalid in (decimal.Decimal("Infinity"), decimal.Decimal("-1")):
        grid = dict.fromkeys(levels, decimal.Decimal("1"))
        grid[levels[3]] = invalid
        with pytest.raises(ValueError):
            quantile_levels.central_band(grid)


def test_emission_keeps_original_calibration() -> None:
    """A later change to a grid must not rewrite the issued forecast."""
    levels = quantile_levels.QUANTILE_LEVELS
    grid = {level: decimal.Decimal(index) for index, level in enumerate(levels)}
    forecast = distribution_emit.grid_to_distribution(
        grid, horizon="one day", source_hash="synthetic"
    )
    assert forecast.conformal_lower == 1
    assert forecast.conformal_upper == 5
    assert forecast.quantiles == grid
    with pytest.raises(ValueError):
        distribution_emit.grid_to_distribution(
            grid, horizon="", source_hash="synthetic"
        )
    grid.clear()
    assert len(forecast.quantiles) == 7
    assert forecast.quantiles[levels[0]] == 0
    assert forecast.quantiles[levels[-1]] == 6
    with pytest.raises(TypeError):
        forecast.quantiles[levels[0]] = decimal.Decimal(-1)
    with pytest.raises(ValueError):
        distribution_emit.grid_to_distribution(
            grid, horizon="one day", source_hash="synthetic"
        )
