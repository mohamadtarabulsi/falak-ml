# SPDX-License-Identifier: SUL-1.0
"""Independent checks of window membership, release cutoffs and stream keys."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.window_scores import project_window_scores


def _scores() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=5)
    return pd.DataFrame(
        dict(
            unique_id="a",
            ds=dates,
            available_at=dates + pd.Timedelta(nanoseconds=1),
            anomaly_score=[1, 2, 4, 8, 16],
        )
    )


def test_overlapping_endpoints_and_incomplete_edge():
    frame = _scores()
    actual = project_window_scores(frame.iloc[::-1], window=3)
    np.testing.assert_allclose(
        actual.point_score, [7 / 3, 14 / 3, 28 / 3, 12, 16]
    )
    assert actual.n_windows.tolist() == [3, 3, 3, 2, 1]
    assert (
        actual.available_at.tolist()
        == frame.available_at.iloc[[2, 3, 4, 4, 4]].tolist()
    )
    complete = project_window_scores(frame, window=3, min_windows=3)
    pd.testing.assert_frame_equal(complete.head(3), actual.head(3))
    assert complete.tail(2)[["point_score", "available_at"]].isna().all().all()
    assert complete.n_windows.equals(actual.n_windows)


def test_releases_gaps_and_unpublished_values_never_slide_the_window():
    frame = _scores()
    cutoff = frame.ds[4]
    frame.loc[0, "available_at"] = cutoff - pd.Timedelta(nanoseconds=1)
    frame.loc[1, "available_at"] = cutoff
    frame.loc[3, "available_at"] = pd.NaT
    frame["anomaly_score"] = [1, "pending", 4, None, "future"]
    before = frame.copy()
    actual = project_window_scores(frame, window=3, as_of=cutoff)
    pd.testing.assert_frame_equal(frame, before)
    np.testing.assert_allclose(actual.point_score, [2.5, 4, 4, np.nan])
    assert actual.n_windows.tolist() == [2, 1, 1, 0]
    assert actual.available_at[0] == frame.available_at[0]
    assert actual.available_at[1] == frame.available_at[2]
    assert pd.isna(actual.available_at[3])
    assert project_window_scores(frame, window=1, as_of="2025-01-01").empty


@pytest.mark.parametrize(
    "key,other",
    [("signal", "q"), ("unique_id", "b"), ("model", "b"), ("horizon", 2)],
)
def test_projects_each_stream_independently(key, other):
    frame = _scores().assign(
        signal="p", model="a", origin=lambda x: x.ds, horizon=1
    )
    second = frame.assign(**{key: other}, anomaly_score=3)
    combined = pd.concat([frame, second]).sample(frac=1, random_state=1)
    projected = project_window_scores(combined, window=2)
    np.testing.assert_allclose(
        projected.loc[projected[key] != other, "point_score"],
        [1.5, 3, 6, 12, 16],
    )
    assert projected.loc[projected[key] == other, "point_score"].eq(3).all()


def test_no_overflow_or_integer_precision_loss():
    frame = _scores().assign(anomaly_score=1.7e308)
    assert project_window_scores(frame, window=3).point_score.eq(1.7e308).all()
    frame["anomaly_score"] = 2**53 + 1
    frame.loc[1, "available_at"] = frame.ds[4]
    with pytest.raises(ValueError, match="precision"):
        project_window_scores(frame, window=2, as_of=frame.ds[4])


@pytest.mark.parametrize(
    "bad,reason",
    [
        (lambda x: x.drop(columns="available_at"), "available_at"),
        (lambda x: x.drop(columns="anomaly_score"), "anomaly_score"),
        (lambda x: x.assign(available_at=pd.NaT), "requires available_at"),
        (lambda x: x.assign(available_at=x.ds.dt.tz_localize("UTC")), "naive"),
        (lambda x: x.assign(available_at=x.ds - pd.Timedelta(1)), "precedes"),
        (lambda x: x.assign(horizon=0), "positive"),
        (lambda x: x.assign(signal=3), "signal"),
        (lambda x: x.assign(anomaly_score=True), "numeric"),
        (lambda x: x.assign(anomaly_score=np.inf), "finite"),
        (lambda x: pd.concat([x, x]), "one score"),
    ],
)
def test_bad_score_input(bad, reason):
    with pytest.raises(ValueError, match=reason):
        project_window_scores(bad(_scores()), window=2)


def test_bad_support():
    with pytest.raises(ValueError, match="min_windows"):
        project_window_scores(_scores(), window=2, min_windows=3)
