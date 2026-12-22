# SPDX-License-Identifier: SUL-1.0
"""Check lag tables for series that count steps instead of dates."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import StepIndex
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.lag_group import grouped_lag_features
from falak_ml.forecast.lags import lag_features
from falak_ml.forecast.partitioned import partitioned_lag_features

_FIRST = 2**60 + 6
_REQUEST = {1: [lt.RollingMean(3), lt.ExpandingStd()], 4: [lt.RollingMax(2)]}
_TABLES = {
    "own": (lag_features, {}),
    "group": (grouped_lag_features, {"groupby": ["line"]}),
    "match": (partitioned_lag_features, {"partition_by": ["mode"]}),
}


def _cycles(step=3):
    """Machine readings by cycle, with the same table on real dates."""
    rng = np.random.default_rng(3)
    rows = [
        {
            "unique_id": name,
            "ds": tick,
            "y": rng.normal(),
            "line": name[0],
            "mode": int(rng.integers(0, 2)),
            "available_at": tick + int(rng.choice([1, 1, 3])),
            "known_at": 0,
        }
        for name, start in (("a1", 0), ("a2", 5), ("b", 2))
        for tick in range(start, 20)
    ]
    dated = pd.DataFrame(rows).sample(frac=1, random_state=1)
    cycles = dated.copy()
    times = ["ds", "available_at", "known_at"]
    # Between two readings there is room for a publication at each cycle.
    cycles["ds"] = _FIRST + step * dated["ds"]
    cycles["available_at"] = _FIRST + step * dated["available_at"] - 1
    cycles["known_at"] = _FIRST - 1
    for name in times:
        dated[name] = pd.Timestamp("2020-01-01") + pd.to_timedelta(
            dated[name], unit="D"
        )
    dated["available_at"] -= pd.Timedelta(1, unit="ns")
    dated["known_at"] -= pd.Timedelta(1, unit="ns")
    return cycles, dated


@pytest.mark.parametrize("name", list(_TABLES))
def test_steps_give_the_same_numbers_as_dates(name):
    features, options = _TABLES[name]
    cycles, dated = _cycles()
    before = cycles.copy()
    actual = features(cycles, lag_transforms=_REQUEST, freq=3, **options)
    expected = features(dated, lag_transforms=_REQUEST, **options)
    days = (expected["ds"] - pd.Timestamp("2020-01-01")).dt.days
    assert actual["ds"].dtype == np.int64
    assert actual["ds"].tolist() == [_FIRST + 3 * int(day) for day in days]
    pd.testing.assert_frame_equal(
        actual.drop(columns="ds"), expected.drop(columns="ds")
    )
    pd.testing.assert_frame_equal(cycles, before)


@pytest.mark.parametrize("name", ["own", "group"])
def test_an_origin_is_a_step_too(name):
    features, options = _TABLES[name]
    cycles, _ = _cycles()
    options = dict(options, lag_transforms=_REQUEST, freq=3)
    full = features(cycles, **options)
    early = features(cycles, origin=_FIRST + 30, **options)
    assert early["ds"].max() == _FIRST + 30
    pd.testing.assert_frame_equal(
        early, full[full["ds"] <= _FIRST + 30].reset_index(drop=True)
    )
    with pytest.raises(ValueError, match="off the step grid"):
        features(cycles, origin=_FIRST + 31, **options)


def test_errors_use_the_labels_of_the_input():
    cycles, dated = _cycles()
    gone = cycles[cycles["ds"] != _FIRST + 21]
    with pytest.raises(ValueError, match=f"Expected {_FIRST + 21} after"):
        lag_features(gone, freq=3)
    centered = cycles.assign(ds=cycles["ds"] - _FIRST - 9)
    with pytest.raises(ValueError, match="Expected 0 after -3, not 3"):
        lag_features(centered[centered["ds"] != 0], freq=3)
    with pytest.raises(ValueError, match="dates repeat with freq 3.$"):
        lag_features(cycles.assign(ds=cycles["ds"] - _FIRST), freq=1)
    with pytest.raises(ValueError, match="freq=1 to Predictor or to a lag"):
        lag_features(cycles)
    with pytest.raises(ValueError, match="step must be positive"):
        lag_features(cycles, freq=0)
    with pytest.raises(ValueError, match="freq must be a string"):
        lag_features(dated, freq=True)
    with pytest.raises(ValueError, match="ds"):
        lag_features(cycles.drop(columns="ds"), freq=3)


@pytest.mark.parametrize("kind", ["int64", "uint32", "Int64", "object", str])
def test_labels_convert_the_same_in_every_type(kind):
    clock = StepIndex(start=4, step=7)
    labels = pd.Series([11, 4, 18, 11, 4, 1005], name="ds")
    encoded = clock.encode(labels.astype(kind).to_frame())["ds"]
    expected = [clock.stamp(label) for label in labels]
    assert encoded.tolist() == expected
    off = pd.DataFrame({"ds": np.array([4, 12], dtype=np.int32)})
    with pytest.raises(ValueError, match="off the step grid"):
        clock.encode(off)
    late = pd.DataFrame({"ds": [4, 11], "available_at": [12, 5]})
    assert clock.decode(clock.encode(late)).equals(late)
