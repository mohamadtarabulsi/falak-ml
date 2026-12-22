# SPDX-License-Identifier: SUL-1.0
"""Checks corrections, release schedules and paired quantile diagnostics."""

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy

from falak_ml import forecast
from falak_ml.forecast.recalibration import recalibrate_quantiles
from falak_ml.forecast.recalibration import recalibration_scores


def _forecasts(actual, *, start=0, levels=(0.25, 0.5, 0.75), values=(-1, 0, 1)):
    """Builds a series with each outcome released on its target day."""
    days = pd.date_range("2020-01-01", periods=len(actual) + start)[start:]
    return pd.DataFrame(
        {
            "model": "first",
            "unique_id": "north",
            "ds": days.repeat(len(levels)),
            "origin": days.repeat(len(levels)),
            "available_at": days.repeat(len(levels)),
            "horizon": 1,
            "actual": np.repeat(np.asarray(actual, dtype=float), len(levels)),
            "quantile": np.tile(levels, len(days)),
            "prediction": np.tile(values, len(days)).astype(float),
        }
    )


def test_outward_ranks_cold_start_and_paired_scores():
    source = _forecasts([3, 1, 8, 2, 5])
    result = recalibrate_quantiles(source)
    assert (
        result["n_calibration"].tolist() == np.repeat(np.arange(5), 3).tolist()
    )
    assert result["calibrated"].tolist() == [False] * 9 + [True] * 6
    assert result["offset"].iloc[:9].isna().all()
    np.testing.assert_array_equal(result.prediction[:9], source.prediction[:9])
    np.testing.assert_array_equal(result.prediction[9:], [1, 3, 8, 1, 2.5, 8])
    assert not result.rearranged.any()
    scores = recalibration_scores(result)
    assert scores["n"].tolist() == [2] * 3
    median = scores.iloc[1]
    assert median["coverage"] == 0.5
    assert median["raw_coverage"] == 0
    assert median["pinball"] == (1 + 2.5) / 4
    assert median["raw_pinball"] == (2 + 5) / 4
    assert median["pinball_gain"] == (7 - 3.5) / 4


def test_delay_ties_window_and_stride_follow_publication_order():
    data = _forecasts(np.arange(13), levels=(0.5,), values=(0,))
    # Day zero and day two arrive together on day six, before day six itself.
    data.loc[[0, 2], "available_at"] = data.ds.iloc[6]
    data.loc[3, "available_at"] = data.ds.iloc[10]
    result = recalibrate_quantiles(
        data.sample(frac=1, random_state=0), window=3, stride=2, min_count=2
    )
    for index, row in result.iterrows():
        earlier = data[data.available_at < row.origin]
        chosen = earlier.sort_values(["available_at", "origin"]).iloc[::-2][:3]
        assert row.n_calibration == len(chosen)
        if chosen.empty:
            assert pd.isna(row.calibration_end)
        else:
            assert row.calibration_end == chosen.available_at.max()
        if len(chosen) >= 2:
            assert row.prediction == chosen.actual.median(), index
        else:
            assert row.prediction == 0
    changed = data.copy()
    changed.loc[changed.available_at >= data.ds.iloc[6], "actual"] = -500
    replay = recalibrate_quantiles(changed, window=3, stride=2, min_count=2)
    np.testing.assert_array_equal(result.prediction[:7], replay.prediction[:7])


def test_groups_stay_separate_and_unknown_series_stays_raw():
    first = _forecasts(np.arange(6))
    other = first.assign(model="second", prediction=first.prediction - 20)
    south = first.assign(unique_id="south", actual=first.actual + 40)
    further = first.iloc[3:].assign(
        horizon=2,
        origin=first.origin.iloc[3:] - np.timedelta64(1, "D"),
        prediction=first.prediction.iloc[3:] + 50,
    )
    source = pd.concat([first, other, south, further], ignore_index=True)
    future = _forecasts([0], start=7).drop(columns=["actual", "available_at"])
    targets = pd.concat(
        [
            future,
            future.assign(model="second"),
            future.assign(unique_id="south"),
            future.assign(unique_id="new"),
            future.assign(horizon=2, ds=future.ds + np.timedelta64(1, "D")),
        ]
    )
    results = recalibrate_quantiles(source, targets)
    median = results[results["quantile"] == 0.5].set_index(
        ["model", "unique_id", "horizon"]
    )
    assert median.loc[("first", "north", 1), "prediction"] == 2.5
    assert median.loc[("second", "north", 1), "prediction"] == 22.5
    assert median.loc[("first", "south", 1), "prediction"] == 42.5
    assert median.loc[("first", "north", 2), "prediction"] == -47
    assert median.loc[("first", "new", 1), "n_calibration"] == 0
    assert not median.loc[("first", "new", 1), "calibrated"]
    scores = recalibration_scores(
        recalibrate_quantiles(source), by=("horizon", "unique_id")
    )
    # At lead two even the preceding origin's outcome is still embargoed.
    assert sorted(scores.n) == [1] * 3 + [3] * 9


def test_rearrangement_preserves_pre_sort_adjustments():
    source = _forecasts([1, 2, 3], values=(-20, 0, 20))
    later = _forecasts([17, 80], start=3, values=(10, 12, 14))
    grid = recalibrate_quantiles(source, later)
    assert grid.rearranged.all()
    # Even after the first test outcome arrives, it cannot enter calibration.
    assert grid.offset.tolist() == [21, 2, -17] * 2
    assert grid.prediction.tolist() == [-3, 14, 31] * 2
    assert grid.raw_prediction.tolist() == [10, 12, 14] * 2
    assert grid.n_calibration.eq(3).all()


@pytest.mark.parametrize("stride", [1, 2, 7, 1000])
def test_signed_ranks_match_manual_cutoff_replays(stride):
    rng = np.random.default_rng(13)
    count = 110
    quantiles = (0.1, 0.5, 0.9)
    history = _forecasts(rng.normal(size=count), levels=quantiles)
    history["prediction"] = np.sort(rng.normal(size=(count, 3)), axis=1).ravel()
    delays = rng.integers(0, 9, count)
    history["available_at"] += pd.to_timedelta(delays.repeat(3), unit="D")
    output = recalibrate_quantiles(history, stride=stride, window=19)
    dates = history.iloc[::3].reset_index(drop=True)
    errors = (history.actual - history.prediction).to_numpy().reshape(-1, 3)
    for i, origin in enumerate(dates.origin):
        published = dates[dates.available_at < origin]
        indices = published.sort_values(["available_at", "origin"]).index
        chosen = indices[::-stride][:19]
        row = output.iloc[i * 3 : (i + 1) * 3]
        assert row.n_calibration.eq(len(chosen)).all()
        if len(chosen) < 9:
            assert not row.calibrated.any()
            continue
        ordered = np.sort(errors[chosen], axis=0)
        lower = (len(chosen) + 1) // 10 - 1
        expected = [
            ordered[lower, 0],
            np.median(ordered[:, 1]),
            ordered[-1 - lower, 2],
        ]
        np.testing.assert_allclose(row.offset, expected)


def test_real_rolling_forecasts_and_deployment_use_identical_released_errors():
    frame = pd.DataFrame(
        {"ds": pd.date_range("2023-01-01", periods=82), "y": np.arange(82) % 7}
    )
    model = forecast.quantile_regression(
        (0.25, 0.5, 0.75),
        estimator_factory=lambda q: dummy.DummyRegressor(
            strategy="quantile", quantile=q
        ),
    )
    raw = forecast.probabilistic(
        frame, {"reg": model}, horizon=2, windows=12, step=1
    )
    live = forecast.probabilistic(frame.iloc[:-2], {"reg": model}, horizon=2)
    past = raw[raw.ds < live.origin.min()]
    latest = recalibrate_quantiles(past, live, window=4, stride=2)
    walk = recalibrate_quantiles(raw, window=4, stride=2)
    final = walk[walk.origin == live.origin.min()].reset_index(drop=True)
    assert latest.calibrated.all()
    pd.testing.assert_frame_equal(latest, final[latest.columns])
    scores = recalibration_scores(walk, by=("horizon",))
    assert sorted(scores.n) == [6] * 3 + [7] * 3


def test_independent_holdout_corrects_biased_quantiles():
    rng = np.random.default_rng(77)
    history = _forecasts(rng.normal(5, 1, 2000))
    holdout = _forecasts(rng.normal(5, 1, 3000), start=2000)
    scores = recalibration_scores(recalibrate_quantiles(history, holdout))
    np.testing.assert_allclose(scores.coverage, scores["quantile"], atol=0.04)
    assert (scores.pinball_gain > 0).all()
    assert (scores.raw_coverage < 0.01).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stride": True},
        {"window": 0},
        {"min_count": 1.5},
        {"window": 2, "min_count": 3},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        recalibrate_quantiles(_forecasts([1]), **kwargs)


def test_rejects_invalid_history_and_overlapping_holdout():
    grid = _forecasts([1, 2, 3])
    later = _forecasts([4], start=3)
    with pytest.raises(ValueError, match="precede"):
        recalibrate_quantiles(grid, grid)
    with pytest.raises(ValueError, match="matching"):
        recalibrate_quantiles(grid, later.assign(model="unknown"))
    with pytest.raises(ValueError, match="matching"):
        recalibrate_quantiles(grid, later.iloc[:2])
    with pytest.raises(ValueError, match="train_end"):
        recalibrate_quantiles(grid.assign(train_end=grid.origin))
    duplicate = later.assign(
        ds=grid.ds.iloc[-1], origin=grid.origin.iloc[0] - np.timedelta64(1, "D")
    )
    with pytest.raises(ValueError, match="Repeated target"):
        recalibrate_quantiles(pd.concat([grid, duplicate]))
    with pytest.raises(ValueError, match="nondecreasing"):
        recalibrate_quantiles(grid.assign(prediction=-grid.prediction))
    with pytest.raises(ValueError, match="Expected quantile"):
        recalibrate_quantiles(
            grid.drop(columns="quantile").assign(sample=[0, 1, 2] * 3)
        )
    with pytest.raises(ValueError, match="Conflicting actuals"):
        recalibrate_quantiles(
            pd.concat([grid, grid.assign(model="b", actual=0)])
        )
    with pytest.raises(ValueError, match="float64"):
        recalibrate_quantiles(grid.assign(prediction=-1e308, actual=1e308))


def test_diagnostics_require_consistent_eligible_forecasts():
    raw = _forecasts([1, 2, 3, 4])
    result = recalibrate_quantiles(raw)
    with pytest.raises(ValueError, match="recalibrated"):
        recalibration_scores(raw)
    with pytest.raises(ValueError, match="No calibrated"):
        recalibration_scores(result.iloc[:9])
    with pytest.raises(ValueError, match="precede"):
        recalibration_scores(result.assign(calibration_end=result.origin))
    result.loc[10, "calibrated"] = False
    with pytest.raises(ValueError, match="boolean"):
        recalibration_scores(result)


def test_separate_holdout_waits_for_all_delayed_releases():
    past = _forecasts([1, 2, 3])
    holdout = _forecasts([0, 0], start=3)
    past["available_at"] = holdout.origin.min()
    none = recalibrate_quantiles(past)
    assert none.n_calibration.eq(0).all()
    assert none.calibration_end.isna().all()
    results = recalibrate_quantiles(past, holdout)
    assert results.n_calibration.tolist() == [0] * 3 + [3] * 3
    assert results.calibrated.tolist() == [False] * 3 + [True] * 3
    np.testing.assert_allclose(results.prediction, [-1, 0, 1, 1, 2, 3])
