# SPDX-License-Identifier: SUL-1.0
"""Checks which past value stands in for a missing one."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _pretrained_gaps
from tests import pretrained_networks

_DAY = 24


def _repeated(values: np.ndarray, *gaps: slice) -> tuple:
    """Repeats the last value over gaps, as Predictor does."""
    filled = np.zeros(len(values), dtype=bool)
    for gap in gaps:
        filled[gap] = True
    result = pd.Series(values).mask(filled).ffill().to_numpy()
    return result, filled


def _hourly(days: int) -> np.ndarray:
    """Repeats the same day with a peak in the afternoon."""
    return np.tile(np.sin(np.arange(_DAY) / _DAY * 2 * np.pi), days)


def test_nearer_value() -> None:
    """Each series decides by its own past which value replaces a gap."""
    cycle = _hourly(8)
    walk = np.random.default_rng(1).normal(size=len(cycle)).cumsum()
    # The second gap has a donor inside the first one.
    gaps = slice(50, 60), slice(50 + _DAY, 60 + _DAY), slice(-5, None)
    rows = [_repeated(values, *gaps) for values in (cycle, walk)]
    values, filled = (np.stack(part) for part in zip(*rows))
    result = _pretrained_gaps.repeat(values, filled, _DAY)
    np.testing.assert_allclose(result[0], cycle, atol=1e-12)
    np.testing.assert_array_equal(result[1], values[1])


def test_age_of_gap() -> None:
    """The last value stands in at first, and yesterday's one later on."""
    noise = np.random.default_rng(1).normal(size=20 * _DAY) / 10
    cycle = _hourly(20) + noise
    values, filled = _repeated(cycle, slice(-12, None))
    # At this hour the last value is off by 0.26 after one hour on average.
    result = _pretrained_gaps.repeat(values[None], filled[None], _DAY)[0]
    np.testing.assert_array_equal(result[-10:], cycle[-10 - _DAY : -_DAY])


def test_start_of_history() -> None:
    """A gap without a value one season earlier keeps the last one."""
    cycle = _hourly(4)
    values, filled = _repeated(cycle, slice(10, 14), slice(60, 64))
    padded = np.concatenate([np.full(30, np.nan), values])[None]
    marks = np.concatenate([np.zeros(30, dtype=bool), filled])[None]
    result = _pretrained_gaps.repeat(padded, marks, _DAY)[0, 30:]
    np.testing.assert_array_equal(result[10:14], values[10:14])
    np.testing.assert_allclose(result[60:64], cycle[60:64], atol=1e-12)


@pytest.mark.parametrize("name", ["chronos-2", "t0"])
def test_predictor(name, tmp_path) -> None:
    """A network forecasts from the values that Falak chose."""
    reference, factory = pretrained_networks.build(name, tmp_path / name)
    cycle = 10 + _hourly(6)
    data = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025", periods=len(cycle), freq="h"),
            "y": cycle,
        }
    )
    lost = data.drop(index=range(100, 110))
    predictor = forecast.Predictor(6, freq="h", max_gap=10)
    models = {"network": factory(inputs=False)}
    result = predictor.fit(lost, models=models, windows=1).predict()
    np.testing.assert_allclose(
        result["prediction"], reference(cycle, 6), rtol=1e-5
    )
