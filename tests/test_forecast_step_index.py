# SPDX-License-Identifier: SUL-1.0
"""Integer-clock panel, forecast and release-aware component integration."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import (
    Components,
    StepIndex,
    prepare,
    run,
    seasonal,
)


def test_large_step_labels_through_forecast():
    """Backtests and future predictions retain exact labels and lead counts."""
    start = 2**60 + 1
    clock = StepIndex(start=start, step=3)
    data = pd.DataFrame({"ds": range(start, start + 30, 3), "y": range(10)})
    result = run(
        clock.encode(data),
        {"last": seasonal(1)},
        horizon=2,
        windows=2,
        freq=clock.freq,
        ensemble=False,
        select=False,
    )
    past = clock.decode(result.backtest)
    assert past["origin"].tolist() == [start + 18] * 2 + [start + 24] * 2
    assert past["ds"].tolist() == data["ds"].tolist()[-4:]
    assert past["train_end"].tolist() == (past["origin"] - 3).tolist()
    assert past["available_at"].tolist() == (past["ds"] + 2).tolist()
    assert past["prediction"].tolist() == [5, 5, 7, 7]
    future = clock.decode(result.future)
    assert future["ds"].tolist() == [start + 30, start + 33]
    assert future["prediction"].tolist() == [9, 9]
    assert future["horizon"].tolist() == [1, 2]
    assert clock.encode(past).equals(result.backtest)


def test_publication_bridge_and_future_releases():
    """A label arriving at the origin stays out of the history."""
    clock = StepIndex(start=-9, step=2)
    source = pd.DataFrame(
        {
            "ds": [-9, -7, -5, -3],
            "y": [7, 8, 9, None],
            "available_at": pd.array([-8, -6, -3, None], dtype="Int64"),
            "promo": [0, 0, 1, 1],
            "known_at": [-15, -12, -6, -4],
        },
        index=[5, 5, 9, 8],
    )
    data = clock.encode(source)
    pd.testing.assert_frame_equal(clock.decode(data), source)
    panel = prepare(data, freq=clock.freq, known=["promo"])
    history, future = panel.window(clock.stamp(-3), 1)
    assert clock.decode(history)["ds"].tolist() == [-9, -7]
    assert clock.decode(future)["ds"].tolist() == [-5, -3]
    source.loc[8, "known_at"] = -3
    panel = prepare(clock.encode(source), freq=clock.freq, known=["promo"])
    with pytest.raises(ValueError, match="known_at"):
        panel.window(clock.stamp(-3), 1)


def test_wide_values_and_release_matrix():
    """A late publication for one component delays the shared cutoff."""
    clock = StepIndex(start=5, step=np.uint64(2))
    labels = pd.RangeIndex(5, 13, 2, name="ds")
    columns = pd.Index(["east", "west"], name="unique_id")
    values = pd.DataFrame(np.eye(4, 2), index=labels, columns=columns)
    releases = pd.DataFrame(
        [[6, 5], [8, 7], [10, 11], [11, 12]], index=labels, columns=columns
    )
    series = Components.from_wide(
        clock.encode(values, layout="wide"),
        available_at=clock.encode(releases, layout="releases"),
    )
    wide = clock.decode(series.to_wide(), layout="wide")
    pd.testing.assert_frame_equal(wide, values)
    restored = clock.decode(series.available_at, layout="releases")
    pd.testing.assert_frame_equal(restored, releases)
    panel = series.to_panel(freq=clock.freq)
    history, future = panel.window(clock.stamp(11), 1)
    assert clock.decode(history)["ds"].tolist() == [5, 7, 5, 7]
    assert clock.decode(future)["ds"].tolist() == [9, 11, 9, 11]


def test_draws_preserve_coordinates():
    """Wide values with sample coordinates only translate the row index."""
    clock = StepIndex()
    columns = pd.MultiIndex.from_product(
        [["east", "west"], [0, 1]], names=["unique_id", "sample"]
    )
    frame = pd.DataFrame(
        np.eye(3, 4), columns=columns, index=pd.Index([1, 2, 3], name="ds")
    )
    series = Components.from_wide(clock.encode(frame, layout="wide"))
    decoded = clock.decode(series.to_wide(), layout="wide")
    pd.testing.assert_frame_equal(decoded, frame)


def test_nullable_big_releases_and_signed_minimum():
    """Absent releases do not coerce neighboring values to floats."""
    start = -(2**63)
    clock = StepIndex(start=start)
    data = pd.DataFrame(
        {
            "ds": [str(start), str(start + 1)],
            "static_at": pd.array([None, start + 1], dtype="Int64"),
        }
    )
    encoded = clock.encode(data)
    encoded["ds"] = encoded["ds"].dt.tz_localize("UTC").dt.tz_convert("Japan")
    pd.testing.assert_frame_equal(
        clock.decode(encoded), data.astype({"ds": "int64"})
    )


@pytest.mark.parametrize(
    "value", [True, False, 1.0, "1.0", "1e7", 2**63, np.timedelta64(1, "D")]
)
def test_invalid_labels(value):
    with pytest.raises(ValueError, match="64-bit"):
        StepIndex().stamp(value)


@pytest.mark.parametrize("step", [-1, 0, 2**63 - 1, 2**53 + 3])
def test_invalid_frequencies(step):
    with pytest.raises(ValueError, match="step"):
        StepIndex(step=step)


@pytest.mark.parametrize("sign", [-1, 1])
def test_offset_and_label_overflow(sign):
    clock = StepIndex(start=sign * (2**63 - 1))
    with pytest.raises(ValueError, match="nanosecond range"):
        clock.stamp(-sign)
    frame = pd.DataFrame({"ds": [pd.Timestamp(2 * sign, unit="ns")]})
    with pytest.raises(ValueError, match="64-bit range"):
        clock.decode(frame)


def test_axes_and_missing_values():
    clock = StepIndex(step=2)
    with pytest.raises(ValueError, match="Missing"):
        clock.encode(pd.DataFrame({"ds": [None]}))
    with pytest.raises(ValueError, match="Missing"):
        clock.decode(pd.DataFrame({"ds": [pd.NaT]}))
    with pytest.raises(ValueError, match="step grid"):
        clock.stamp(1)
    with pytest.raises(ValueError, match="step grid"):
        clock.decode(pd.DataFrame({"ds": [pd.Timestamp(1, unit="ns")]}))
    with pytest.raises(ValueError, match="nanosecond range"):
        clock.decode(pd.DataFrame({"ds": np.array(["3012"], "datetime64[s]")}))
    with pytest.raises(ValueError, match="datetime"):
        clock.decode(pd.DataFrame({"ds": [0, 2]}))
    with pytest.raises(ValueError, match="unique columns"):
        clock.encode(pd.DataFrame(columns=["ds", "ds"]))
    with pytest.raises(ValueError, match="ds column"):
        clock.encode(pd.DataFrame({"y": [1]}))
    with pytest.raises(ValueError, match="layout"):
        clock.encode(pd.DataFrame({"ds": [0]}), layout="unknown")
