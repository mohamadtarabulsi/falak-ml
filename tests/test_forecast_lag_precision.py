# SPDX-License-Identifier: SUL-1.0
"""Check dense lag preparation and recursive means against pandas."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import lags, panel


def _blocks(values, freq="D"):
    """Build sorted series that repeat the same nonempty calendar."""
    count, size = values.shape
    names = [f"s{i:02}" for i in range(count)]
    dates = pd.date_range("2022-01-03", periods=size, freq=freq)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(names, size),
            "ds": np.tile(dates, count),
            "y": values.ravel(),
        }
    )


@pytest.mark.parametrize("alpha", [0.3, 0.975, 1.0, 1e-8, 5e-324])
def test_ewm_precision(alpha):
    """Exercise cancellation, long constant sequences and extreme magnitudes."""
    rng = np.random.default_rng(291)
    size = 400
    values = np.stack(
        [
            np.full(size, np.finfo(float).max),
            np.full(size, 1.73e50),
            np.full(size, 1e150),
            rng.normal(size=size) * 1e-280,
            rng.normal(size=size) * 1e300,
            np.tile([1e250, -1e250 * (1 - alpha)], size // 2),
        ]
    )
    frame = _blocks(values)
    features = lags.lag_features(frame, lags=(), ewm=alpha)
    expected = pd.DataFrame(values.T).ewm(alpha=alpha, adjust=False).mean()
    actual = features.ewm_mean.to_numpy().reshape(len(values), -1)
    assert np.isnan(actual[:, 0]).all()
    expected = expected.to_numpy().T
    np.testing.assert_allclose(actual[:3, 1:], expected[:3], rtol=1e-14, atol=0)
    # Where values cancel, processors that round a product and a sum once, such
    # as Apple's, keep other last digits. Allow for the steps that still count.
    scale = pd.DataFrame(np.abs(values).T).ewm(alpha=alpha, adjust=False).mean()
    steps = min(size, 8 / alpha)
    allowed = steps * np.finfo(float).eps * scale.to_numpy().T
    assert (np.abs(actual[:, 1:] - expected) <= allowed).all()


@pytest.mark.parametrize("freq", ["B", "ME", "W-THU", "3h"])
@pytest.mark.parametrize("dtype", ["object", "category", "string"])
def test_dense_calendar_matches_scrambled_rows(freq, dtype):
    """Validate anchored releases and the unobserved suffix on every path."""
    values = np.random.default_rng(79).normal(size=(9, 32))
    frame = _blocks(values, freq)
    frame["unique_id"] = frame.unique_id.astype(dtype)
    frame.index = np.zeros(len(frame), dtype=int)
    prepared = panel.prepare(frame, freq=freq)
    dates = pd.date_range(frame.ds.iloc[0], periods=33, freq=freq)
    expected = dates[1:] - pd.Timedelta(1, unit="ns")
    np.testing.assert_array_equal(
        prepared.frame.available_at, np.tile(expected, len(values))
    )
    with_future = pd.concat(
        [
            frame.sample(frac=1, random_state=421),
            frame.iloc[::32].assign(ds=dates[-1], y=np.nan),
        ]
    )
    options = {"freq": freq, "ewm": 0.25, "rolling": (4,), "expanding": True}
    pd.testing.assert_frame_equal(
        lags.lag_features(frame, **options),
        lags.lag_features(with_future, **options),
    )
    frame["y"] = 0.0
    exposed = prepared.frame
    exposed["y"] = -2.0
    np.testing.assert_array_equal(prepared.frame.y, values.ravel())


def test_noncontiguous_calendar():
    """Reject a shared gap even when date blocks appear identical."""
    frame = _blocks(np.ones((3, 30)), "B")
    missing = frame.loc[frame.ds != frame.ds.iloc[2]]
    with pytest.raises(ValueError):
        lags.lag_features(missing, freq="B")
    with pytest.raises(ValueError, match="Duplicate"):
        lags.lag_features(pd.concat([frame, frame[:1]]), freq="B")


def test_bad_labels_and_nonfinite_values_within_runs():
    """Reject an invalid label even when located late in a repeated block."""
    frame = _blocks(np.ones((4, 20)))
    invalid = frame.copy()
    invalid.loc[75, "unique_id"] = "s03 "
    with pytest.raises(ValueError, match="unique_id"):
        lags.lag_features(invalid)
    frame.loc[75, "y"] = -np.inf
    with pytest.raises(ValueError, match="finite"):
        lags.lag_features(frame)
