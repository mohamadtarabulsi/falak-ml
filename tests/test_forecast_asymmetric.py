# SPDX-License-Identifier: SUL-1.0
"""Tests signed calibration against independent finite-sample ranks."""

import math

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.asymmetric import asymmetric_intervals
from falak_ml.forecast.asymmetric import interval_diagnostics


def _data(n=20):
    times = pd.date_range("2024-01-01", periods=n)
    return pd.DataFrame(
        {
            "model": "naive",
            "unique_id": "x",
            "horizon": 1,
            "origin": times,
            "ds": times,
            "available_at": times,
            "actual": np.arange(1, n + 1, dtype=float),
            "prediction": 0.0,
        }
    )


def test_exact_rank_threshold_and_biased_predictions():
    history = _data()
    original = history.copy()
    result = asymmetric_intervals(history, history)
    assert result[["lower", "upper"]].iloc[:-1].isna().all().all()
    assert result.iloc[-1]["lower"] == 1.0
    assert result.iloc[-1]["upper"] == 19.0
    np.testing.assert_array_equal(result.n_calibration, range(20))
    pd.testing.assert_frame_equal(history, original)

    target = history.tail(1).drop(columns=["actual", "available_at"])
    shifted = asymmetric_intervals(
        history, target.assign(prediction=-3.0), level=0.8, lower_tail=0.25
    )
    assert shifted.iloc[0]["lower"] == -2.0
    assert shifted.iloc[0]["upper"] == 14.0


@pytest.mark.parametrize("window", [None, 15, 25, 999])
def test_signed_bounds_against_release_sorted_reference(window):
    rng = np.random.default_rng(43)
    frame = _data(80)
    frame["actual"] = rng.normal(size=80)
    frame["prediction"] = rng.normal(size=80)
    frame["available_at"] += pd.to_timedelta(rng.integers(0, 10, 80), unit="D")
    frame = frame.sample(frac=1, random_state=42)
    frame.index = [7] * len(frame)
    result = asymmetric_intervals(
        frame, frame, level=0.6, lower_tail=0.25, window=window
    )
    assert result.index.equals(frame.index)
    for row in result.itertuples():
        earlier = frame[frame.available_at < row.origin].sort_values(
            ["available_at", "origin"]
        )
        if window is not None:
            earlier = earlier.tail(window)
        n = len(earlier)
        assert row.n_calibration == n
        if n < 9:
            assert math.isnan(row.lower) and math.isnan(row.upper)
        else:
            errors = np.sort(earlier.actual - earlier.prediction)
            assert row.lower == pytest.approx(
                row.prediction + errors[(n + 1) // 10 - 1]
            )
            assert row.upper == pytest.approx(
                row.prediction + errors[(7 * (n + 1) - 1) // 10]
            )


def test_keeps_groups_separate_and_excludes_exact_cutoff():
    frame = _data()
    history = frame.copy()
    history.loc[0, "available_at"] = frame.ds.iloc[-1]
    other = frame.assign(model="different", prediction=20.0)
    target = frame.tail(1)
    result = asymmetric_intervals(
        pd.concat([history, other.assign(available_at=history.available_at)]),
        pd.concat(
            [
                target,
                other.tail(1),
                target.assign(horizon=2),
                target.assign(unique_id="unseen"),
            ]
        ),
        level=0.8,
    )
    assert result.n_calibration.tolist() == [18, 18, 0, 0]
    np.testing.assert_allclose(result.lower, [2, 2, np.nan, np.nan])
    np.testing.assert_allclose(result.upper, [19, 19, np.nan, np.nan])


def test_diagnostics_tail_costs_closed_limits_and_delayed_truth():
    frame = _data(6).assign(actual=[0, 1, 4, 7, -8, 99], lower=1.0, upper=4.0)
    frame.loc[4, ["lower", "upper"]] = np.nan
    unavailable = frame.assign(unique_id="unseen", lower=np.nan, upper=np.nan)
    result = interval_diagnostics(
        pd.concat([frame, unavailable]),
        level=0.6,
        lower_tail=0.25,
        by=("horizon", "unique_id"),
        as_of="2024-01-06",
    ).set_index("unique_id")
    row = result.loc["x"]
    assert (row.n, row.n_intervals, row.n_below, row.n_above) == (5, 4, 1, 1)
    assert row.coverage == 0.5
    assert row.coverage_gap == pytest.approx(-0.1)
    assert row.below_gap == pytest.approx(0.15)
    assert row.above_gap == pytest.approx(-0.05)
    assert row.mean_width == 3
    assert row.interval_score == pytest.approx(8)
    assert result.loc["unseen", "n_intervals"] == 0
    assert np.isnan(result.loc["unseen", "coverage"])
    assert np.isnan(result.loc["unseen", "interval_score"])


def test_excludes_unpublished_outlier():
    frame = _data().assign(lower=0.0, upper=20.0)
    frame.loc[0, "available_at"] = frame.ds.iloc[-1]
    frame.loc[0, "actual"] = -100
    filtered = interval_diagnostics(frame, as_of=frame.ds.iloc[-1])
    assert filtered.iloc[0].coverage == 1
    assert filtered.iloc[0].n == 18
    with pytest.raises(ValueError, match="released"):
        interval_diagnostics(frame, as_of="2023-12-31")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"level": True},
        {"level": 1.0},
        {"lower_tail": 0.0},
        {"lower_tail": np.inf},
        {"lower_tail": np.nan},
        {"window": False},
        {"window": 0},
    ],
)
def test_invalid_settings(kwargs):
    frame = _data()
    with pytest.raises(ValueError):
        asymmetric_intervals(frame, frame, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lower": 1, "upper": 0},
        {"lower": np.nan, "upper": 1},
        {"lower": 1},
        {"lower": 0, "upper": np.inf},
        {},
    ],
)
def test_invalid_pairs(kwargs):
    with pytest.raises(ValueError):
        interval_diagnostics(_data().assign(**kwargs))


@pytest.mark.parametrize("by", ["origin", ("model",), ("horizon", "horizon")])
def test_invalid_groups(by):
    with pytest.raises(ValueError, match="group"):
        interval_diagnostics(_data(), by=by)


@pytest.mark.parametrize("column", ["actual", "available_at"])
def test_conflicting_observations(column):
    history = _data()
    other = history.assign(model="copy")
    other.loc[0, column] = history.loc[1, column]
    with pytest.raises(ValueError, match="Conflicting"):
        asymmetric_intervals(pd.concat([history, other]), history)


def test_overflow_is_detected():
    history = _data().assign(actual=1e308)
    with pytest.raises(ValueError, match="bounds"):
        asymmetric_intervals(history, history.tail(1).assign(prediction=1e308))
    with pytest.raises(ValueError, match="score"):
        interval_diagnostics(history.assign(lower=-1e308, upper=0.0))
