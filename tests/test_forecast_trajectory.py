# SPDX-License-Identifier: SUL-1.0
"""Check simultaneous calibration against explicit issue-level ranks."""

import math

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import scoring
from falak_ml.forecast.trajectory import trajectory_intervals
from falak_ml.forecast.trajectory import trajectory_scores


def _panel(n=8, leads=(1, 2), step=2):
    origin = pd.date_range("2024-01-01", periods=n, freq=f"{step}D")
    origin = origin.repeat(len(leads))
    horizon = np.tile(leads, n)
    dates = origin + pd.to_timedelta(horizon - 1, unit="D")
    return pd.DataFrame(
        {
            "model": "naive",
            "unique_id": 1,
            "horizon": horizon,
            "origin": origin,
            "ds": dates,
            "available_at": dates,
            "actual": 0.0,
            "prediction": np.arange(1.0, len(dates) + 1),
        }
    )


def test_worst_scaled_lead_determines_whole_trajectory():
    history = _panel(n=3, leads=(1, 3), step=3)
    history["prediction"] = [1, -10, -2, 2, 4, 2]
    target = _panel(n=4, leads=(1, 3), step=3).tail(2)
    target = target.drop(columns=["actual", "available_at"])
    target.index = [8, 8]
    band = trajectory_intervals(
        history, target, level=0.5, horizon_scale=[1, 1, 2]
    )
    # Row maxima are 5, 2 and 4. The second order statistic is 4.
    np.testing.assert_array_equal(band["lower"], [3, 0])
    np.testing.assert_array_equal(band["upper"], [11, 16])
    np.testing.assert_array_equal(band["n_calibration"], [3, 3])
    pd.testing.assert_frame_equal(band[target.columns], target)


@pytest.mark.parametrize("window", [None, 3, 27])
def test_release_ordered_reference_random_delays_and_overlapping_paths(window):
    rng = np.random.default_rng(28)
    frame = _panel(n=26, leads=(1, 2, 5), step=1)
    days = frame["ds"].dt.day.to_numpy()
    delays = rng.integers(0, 7, size=32)[days]
    frame["available_at"] += pd.to_timedelta(delays, unit="D")
    frame["prediction"] = rng.normal(size=len(frame))
    frame["actual"] = days / 20
    frame = frame.sample(frac=1.0, random_state=18)
    frame.index = pd.Index([9] * len(frame), name="origin")
    original = frame.copy()
    result = trajectory_intervals(frame, frame, level=0.75, window=window)
    pd.testing.assert_frame_equal(frame, original)
    assert result.index.equals(original.index)

    scores = []
    for origin, group in frame.reset_index(drop=True).groupby("origin"):
        score = (group.prediction - group.actual).abs().max()
        scores.append((group.available_at.max(), origin, score))
    for row in result.itertuples():
        earlier = [r for r in sorted(scores) if r[0] < row.origin]
        if window is not None:
            earlier = earlier[-window:]
        count = len(earlier)
        rank = math.ceil(0.75 * (count + 1))
        assert row.n_calibration == count
        if rank <= count:
            radius = sorted(r[2] for r in earlier)[rank - 1]
            assert row.lower == pytest.approx(row.prediction - radius)
            assert row.upper == pytest.approx(row.prediction + radius)
        else:
            assert math.isnan(row.lower) and math.isnan(row.upper)


def test_strict_latest_release_and_no_same_timestamp_leakage():
    history = _panel(n=4)
    history.loc[0, "available_at"] = history.ds.iloc[4]
    history.loc[0, "prediction"] = 1000.0
    result = trajectory_intervals(history, history, level=0.5)
    np.testing.assert_array_equal(
        result.n_calibration, [0, 0, 0, 0, 1, 1, 3, 3]
    )
    assert result.iloc[4].upper == 9.0
    assert result.iloc[6].upper == 13.0
    history.loc[0, "actual"] = 500.0
    changed = trajectory_intervals(history, history, level=0.5)
    pd.testing.assert_frame_equal(result.iloc[2:6], changed.iloc[2:6])


def test_calibration_and_scores_can_thin_overlapping_issues():
    frame = _panel(n=7, leads=(1, 3), step=1).sample(frac=1, random_state=3)
    result = trajectory_intervals(frame, frame, disjoint=True, level=0.5)
    counts = result.groupby("origin").n_calibration.first()
    np.testing.assert_array_equal(counts, [0, 0, 0, 1, 1, 1, 2])
    assert trajectory_scores(result).iloc[0].n == 7
    summary = trajectory_scores(result, disjoint=True).iloc[0]
    assert summary.n == 3
    assert summary.n_intervals == 2
    assert summary.joint_coverage == 0.0


def test_group_isolation_and_staggered_histories():
    frame = _panel(n=4)
    other = frame.tail(4).assign(unique_id=2, prediction=100.0)
    third = frame.assign(model="another", prediction=200.0)
    history = pd.concat([other, frame, third])
    future = _panel(n=5).tail(2)
    targets = pd.concat(
        [
            future,
            future.assign(unique_id=2),
            future.assign(model="another"),
            future.assign(unique_id=3),
        ]
    )
    band = trajectory_intervals(history, targets, level=0.5)
    np.testing.assert_array_equal(band.n_calibration, [4, 4, 2, 2, 4, 4, 0, 0])
    np.testing.assert_array_equal(
        band.upper, [15, 16, 109, 110, 209, 210, np.nan, np.nan]
    )
    scored = trajectory_scores(band, by=("unique_id",))
    assert list(scored.n_intervals) == [1, 1, 0, 1]
    assert math.isnan(scored.iloc[2].joint_coverage)


def test_score_complete_paths_with_strict_as_of_and_endpoint_hits():
    frame = _panel(n=5)
    frame["lower"] = [-1, 0, -1, -1, 1, 1, np.nan, 1, 1, 1]
    frame["upper"] = [0, 2, -0.5, 1, 3, 5, np.nan, 2, 2, 2]
    frame.loc[8, "available_at"] = frame.ds.iloc[-1]
    scored = trajectory_scores(frame, as_of="2024-01-10").iloc[0]
    assert (scored.n, scored.n_released, scored.n_intervals) == (5, 4, 3)
    assert scored.joint_coverage == pytest.approx(1 / 3)
    assert scored.marginal_coverage == 0.5
    assert scored.mean_width == pytest.approx(11.5 / 6)
    # The fifth issue is neither released nor scored at its exact release.
    earlier = trajectory_scores(frame, as_of="2024-01-09", by=("origin",))
    assert len(earlier) == 4
    assert earlier.n_intervals.sum() == 3
    assert math.isnan(earlier.iloc[-1].mean_width)


def test_single_lead_equals_existing_conformal_intervals():
    frame = _panel(n=12, leads=(3,), step=3)
    frame["horizon"] = frame.horizon.astype("Int64")
    frame["unique_id"] = frame.unique_id.astype("Int64")
    band = trajectory_intervals(frame, frame)
    pd.testing.assert_frame_equal(band, scoring.intervals(frame, frame))
    assert math.isnan(band.upper.iloc[8])
    assert band.upper.iloc[9] == 19


def test_empty_inputs_have_no_evidence():
    rows = _panel()
    empty = rows.iloc[:0]
    assert trajectory_intervals(rows, empty).empty
    assert trajectory_intervals(empty, empty).empty
    result = trajectory_intervals(empty, rows)
    assert result.lower.isna().all()
    assert result.n_calibration.sum() == 0
    with pytest.raises(ValueError, match="issued"):
        trajectory_scores(result, as_of="2024-01-01")


@pytest.mark.parametrize(
    "policy", [0.5, (), [True, 1], [0, 1], [np.inf, 1], [1]]
)
def test_scale_requires_positive_finite_values_for_all_leads(policy):
    rows = _panel()
    with pytest.raises(ValueError, match="horizon_scale"):
        trajectory_intervals(rows, rows, horizon_scale=policy)


def test_reject_bad_groups_incomplete_paths_and_time_reversal():
    frame = _panel()
    with pytest.raises(ValueError, match="disjoint"):
        trajectory_intervals(frame, frame, disjoint=1)
    with pytest.raises(ValueError, match="grouping"):
        trajectory_scores(frame, by=("horizon",))
    with pytest.raises(ValueError, match="lower and upper"):
        trajectory_scores(frame)
    with pytest.raises(ValueError, match="horizon grid"):
        trajectory_intervals(frame, frame.iloc[1:])
    with pytest.raises(ValueError, match="horizon grid"):
        trajectory_intervals(frame, frame.assign(horizon=frame.horizon + 1))
    with pytest.raises(ValueError, match="increase"):
        trajectory_intervals(frame, frame.assign(horizon=3 - frame.horizon))
    with pytest.raises(ValueError, match="Duplicate"):
        trajectory_intervals(pd.concat([frame, frame]), frame)


def test_conflicting_labels_across_issues_or_models():
    frame = _panel(step=1)
    frame.loc[1, "actual"] = 1.0
    with pytest.raises(ValueError, match="actuals"):
        trajectory_intervals(frame, frame)
    frame.loc[1, "available_at"] += pd.Timedelta(1, "D")
    with pytest.raises(ValueError, match="release times"):
        trajectory_scores(frame.assign(lower=0, upper=1))


def test_overflow_is_an_error_instead_of_infinite_width():
    frame = _panel()
    with pytest.raises(ValueError, match="band exceeds"):
        trajectory_intervals(
            frame, frame, level=0.5, horizon_scale=[1e-300, 1e200]
        )
    with pytest.raises(ValueError, match="width exceeds"):
        trajectory_scores(frame.assign(lower=-1e308, upper=1e308))
