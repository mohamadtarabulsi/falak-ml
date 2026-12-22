# SPDX-License-Identifier: SUL-1.0
"""Checks timestamp-aware scalar mapping and release preservation."""

import math

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import Components


def _paths():
    """Creates two components with late releases, static data and two draws."""
    dates = pd.date_range("2025-01-01", periods=4, tz="US/Eastern")
    releases = np.repeat(
        dates.tz_convert(None).to_numpy(dtype="datetime64[ns]")[:, None],
        2,
        axis=1,
    )
    releases[2, 1] = np.datetime64("2025-01-05T00:00:00.012345678")
    return Components(
        np.arange(16).reshape(4, 2, 2),
        dates=dates,
        components=("b", "a"),
        static=pd.DataFrame({"store": [2, 1]}, index=["b", "a"]),
        available_at=releases,
    )


@pytest.mark.parametrize("function", [np.sqrt, math.sqrt])
def test_scalar_map_each_component_and_draw(function):
    source = _paths()
    mapped = source.map(function)
    assert mapped.components == source.components
    pd.testing.assert_index_equal(mapped.dates, source.dates)
    pd.testing.assert_frame_equal(mapped.available_at, source.available_at)
    pd.testing.assert_frame_equal(mapped.static, source.static)
    values = np.arange(16).reshape(4, 2, 2)
    np.testing.assert_allclose(mapped.to_array(), np.sqrt(values))
    np.testing.assert_array_equal(source.to_array(), values)


def test_with_time_uses_observation_not_release_time():
    source = _paths()
    seen = []

    def convert(stamp, value):
        assert isinstance(stamp, pd.Timestamp)
        assert stamp.tz is None
        assert isinstance(value, float)
        seen.append(stamp)
        return int(value) + 100 * stamp.day + stamp.hour

    mapped = source.map(convert, with_time=True)
    assert seen == list(source.dates.repeat(4))
    offsets = np.array([105, 205, 305, 405])[:, None, None]
    np.testing.assert_array_equal(
        mapped.to_array(), source.to_array() + offsets
    )
    history, _ = mapped.mean().to_panel().window(source.dates[-1], 1)
    assert history["ds"].max() == source.dates[1]


def test_numpy_functions_run_once_on_all_cells():
    """A loop would warn about the first zero before the check for infinity."""
    source = _paths()
    with pytest.raises(ValueError, match="finite"):
        source.map(np.log)
    with pytest.raises(TypeError):
        source.map(np.log, with_time=True)
    shifted = source + 1
    np.testing.assert_allclose(
        shifted.map(np.log).to_array(), shifted.map(math.log).to_array()
    )
    doubled = source.map(np.frompyfunc(lambda value: value * 2, 1, 1))
    np.testing.assert_array_equal(doubled.to_array(), source.to_array() * 2)


def test_map_no_assumed_release():
    source = Components([1, 2], dates=pd.date_range("2025", periods=2))
    mapped = source.map(lambda x: np.int64(x * 3))
    assert mapped.available_at is None
    np.testing.assert_array_equal(mapped.to_array().ravel(), [3, 6])


@pytest.mark.parametrize(
    "invalid",
    [
        np.nan,
        -np.inf,
        2**53 + 1,
        10**1000,
        np.uint64(2**63 + 1),
        None,
        [1],
        1j,
        np.array(3.0),
        True,
        "1",
        np.ma.masked,
    ],
)
def test_invalid_mapping_result(invalid):
    with pytest.raises(ValueError):
        _paths().map(lambda _: invalid)


def test_wrong_signature_and_callback_errors():
    source = _paths()
    with pytest.raises(ValueError, match="callable"):
        source.map(42)
    with pytest.raises(ValueError, match="boolean"):
        source.map(int, with_time=1)
    with pytest.raises(ZeroDivisionError):
        source.map(lambda value: 1 / value)
