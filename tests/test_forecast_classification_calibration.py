# SPDX-License-Identifier: SUL-1.0
"""Checks temperature scaling against analytical fits and publication order."""

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from sklearn.dummy import DummyClassifier

from falak_ml import forecast

from falak_ml.forecast.classification_calibration import (
    calibrate_classification,
    replay_classification,
)


def _history():
    days = pd.date_range("2026-01-01", periods=8)
    return pd.DataFrame(
        {
            "model": "tree",
            "unique_id": "farm",
            "origin": days,
            "ds": days,
            "horizon": 1,
            "prob_dry": 0.9,
            "prob_wet": 0.1,
            "prediction": "dry",
            "actual": ["dry", "dry", "dry", "wet"] * 2,
            "available_at": days + pd.Timedelta(hours=1),
        }
    )


def _future(frame):
    return frame.drop(columns=["actual", "available_at"])


def _labels(frame):
    return frame[["unique_id", "ds", "actual", "available_at"]].rename(
        columns={"actual": "y"}
    )


def test_closed_form_temperature_and_reliability():
    """Odds of nine to one should become three to one on a 75% hit rate."""
    history = _history()
    costs = pd.DataFrame(
        {"wait": [0, 4], "cover": [1, 0]}, index=["dry", "wet"]
    )
    result = replay_classification(
        history, as_of="2026-01-09", min_rows=4, window=4, costs=costs
    )
    out = result.calibrated
    assert out["n_calibration"].tolist() == [0, 1, 2, 3, 4, 4, 4, 4]
    assert pd.isna(out["calibration_end"].iloc[0])
    assert (
        out["calibration_end"].tolist()[1:]
        == history["available_at"].tolist()[:-1]
    )
    np.testing.assert_allclose(out["temperature"], [1] * 4 + [2] * 4)
    np.testing.assert_allclose(out["prob_dry"], [0.9] * 4 + [0.75] * 4)
    np.testing.assert_allclose(out["prob_wet"], [0.1] * 4 + [0.25] * 4)
    before = result.before.scores.iloc[0]
    after = result.after.scores.iloc[0]
    assert before["macro_ece"] == pytest.approx(0.15)
    assert after["macro_ece"] == pytest.approx(0.075)
    assert before["brier"] == pytest.approx(0.42)
    assert after["brier"] == pytest.approx(0.3975)
    assert before["accuracy"] == after["accuracy"] == 0.75
    assert after["log_loss"] < before["log_loss"]
    assert len(result.before.reliability) == 2
    assert len(result.after.reliability) == 4
    assert result.before.decisions["action"].tolist() == ["wait"] * 8
    assert (
        result.after.decisions["action"].tolist()
        == ["wait"] * 4 + ["cover"] * 4
    )
    pd.testing.assert_frame_equal(history, _history())


def test_multiclass_order_against_direct_minimization():
    history = _history().assign(prob_dry=0.8, prob_wet=0.15, prob_fog=0.05)
    history.loc[6, "actual"] = "fog"
    future = _future(history.tail(1))
    future["prob_dry"] = future.pop("prob_dry")
    result = calibrate_classification(history, future, by=(), min_rows=3)

    def log_loss(temperature):
        powered = np.array([0.8, 0.15, 0.05]) ** (1 / temperature)
        return -np.log(powered / powered.sum()) @ np.array([5, 1, 1])

    reference = optimize.minimize_scalar(
        log_loss, method="bounded", bounds=(0.25, 4.0)
    )
    assert reference.success
    assert result["temperature"].item() == pytest.approx(reference.x, abs=1e-5)
    expected = np.array([0.8, 0.15, 0.05]) ** (1 / reference.x)
    np.testing.assert_allclose(
        result[["prob_dry", "prob_wet", "prob_fog"]].to_numpy()[0],
        expected / expected.sum(),
        rtol=1e-5,
    )


def test_only_released_outcomes_at_each_origin_and_evaluation_cutoff():
    history = _history()
    labels = _labels(history)
    labels.loc[3, "available_at"] = history.loc[5, "origin"]
    labels.loc[7, "y"] = "unpublished"
    forecasts = _future(history)
    result = replay_classification(
        forecasts, labels=labels, as_of="2026-01-08 01:00", min_rows=3
    )
    out = result.calibrated
    assert out["temperature"].iloc[5] == 0.25
    assert out["n_calibration"].iloc[5] == 4
    assert out["n_calibration"].iloc[6] == 6
    assert out["temperature"].iloc[6] > 1
    assert (
        result.before.scores["n"].item() == result.after.scores["n"].item() == 7
    )
    # Even an invalid class is invisible before its release.
    labels.loc[3, "y"] = "invalid"
    earlier = calibrate_classification(
        forecasts, forecasts.iloc[4:6], labels=labels, min_rows=3
    )
    pd.testing.assert_frame_equal(_future(out.iloc[4:6]), earlier)


def test_no_eligible_outcomes_and_new_groups_use_identity():
    first = _history().head(1)
    result = calibrate_classification(first, _future(first), min_rows=1)
    assert result["temperature"].item() == 1
    assert result["n_calibration"].item() == 0
    assert result["calibration_end"].isna().all()
    history = _history().iloc[:4]
    future = _future(_history().tail(1))
    batch = pd.concat(
        [
            future.assign(model="new"),
            future.assign(horizon=2, unique_id="mill"),
            future.assign(unique_id="hill"),
            future,
        ]
    )
    output = calibrate_classification(
        history, batch, by=("unique_id", "horizon"), min_rows=1
    )
    assert output.index.equals(batch.index)
    np.testing.assert_allclose(output["temperature"], [1, 1, 1, 2])
    assert output["n_calibration"].tolist() == [0, 0, 0, 4]
    pooled = calibrate_classification(history, batch, min_rows=1)
    np.testing.assert_allclose(pooled["temperature"], [1, 1, 2, 2])


def test_window_keeps_ties_and_is_independent_of_row_order():
    history = _history().head(4)
    two = pd.concat([history, history.assign(unique_id="mill")])
    future = _future(_history().tail(1))
    expected = calibrate_classification(two, future, window=3, min_rows=3)
    assert expected["n_calibration"].item() == 4
    assert expected["temperature"].item() == 4
    shuffled = calibrate_classification(
        two.sample(frac=1, random_state=14), future, window=3, min_rows=3
    )
    pd.testing.assert_frame_equal(expected, shuffled)


def test_integer_classes_and_exact_zero():
    history = (
        _history()
        .assign(actual=[1, 1, 1, 0] * 2, prediction=0, prob_dry=1, prob_wet=0)
        .rename(columns={"prob_dry": "prob_0", "prob_wet": "prob_1"})
    )
    out = calibrate_classification(
        history, _future(history.tail(1)), min_rows=3, bounds=(0.5, 2)
    )
    assert out["temperature"].item() == 2
    assert 0 < out["prob_1"].item() < 1
    assert out["prediction"].item() == 0
    assert (out["prob_0"] + out["prob_1"]).item() == pytest.approx(1)


def test_flat_likelihood_retains_unit_temperature():
    history = _history().assign(prob_dry=0.5, prob_wet=0.5)
    future = _future(_history().tail(1))
    out = calibrate_classification(history, future, min_rows=1)
    assert out["temperature"].item() == 1
    assert out["prob_dry"].item() == 0.9


@pytest.mark.parametrize(
    "settings",
    [
        {"by": "horizon"},
        {"by": ("origin",)},
        {"by": ("horizon", "horizon")},
        {"bounds": (True, 2.0)},
        {"bounds": (0.01, float("inf"))},
        {"bounds": (0.8, 0.2)},
        {"bounds": (0.5, float("nan"))},
        {"bounds": (0.0, 2.0)},
        {"bounds": (0.8,)},
        {"min_rows": 0},
        {"window": False},
        {"window": 2, "min_rows": 3},
    ],
)
def test_invalid_settings_fail_during_cold_start(settings):
    with pytest.raises(ValueError):
        calibrate_classification(
            _history().head(1), _future(_history().head(1)), **settings
        )


def test_invalid_inputs_do_not_produce_scaled_forecasts():
    history = _history()
    future = _future(history.tail(1))
    with pytest.raises(ValueError, match="same classes"):
        calibrate_classification(
            history.rename(columns={"prob_wet": "prob_rain"}), future
        )
    with pytest.raises(ValueError, match="uncalibrated"):
        calibrate_classification(history, future.assign(temperature=1))
    with pytest.raises(ValueError, match="uncalibrated"):
        calibrate_classification(history, future.assign(action="wait"))
    with pytest.raises(ValueError, match="same classes"):
        calibrate_classification(
            history.drop(columns="prob_wet"), _future(history.head(1))
        )
    with pytest.raises(ValueError, match="nonempty"):
        calibrate_classification(history, future.iloc[:0])
    with pytest.raises(ValueError, match="Duplicate forecasts"):
        calibrate_classification(pd.concat([history, history]), future)
    with pytest.raises(ValueError, match="duplicate label"):
        calibrate_classification(
            _future(history),
            future,
            labels=_labels(pd.concat([history, history])),
        )
    with pytest.raises(ValueError, match="No matching"):
        replay_classification(history, as_of="2025-10-01")


def test_live_fit_matches_replay_for_each_overlapping_horizon():
    days = pd.date_range("2026-01-01", periods=60)
    data = pd.DataFrame({"ds": days, "y": np.resize([0, 0, 1, 2], 60)})
    run = forecast.run_classification(
        data,
        models={"prior": DummyClassifier(strategy="prior")},
        classes=(0, 1, 2),
        horizon=3,
        windows=5,
        step=1,
    )
    history = run.backtest.sample(frac=1, random_state=8)
    replay = replay_classification(
        history, as_of=days[-1] + pd.Timedelta(days=1), min_rows=2
    )
    for origin, rows in replay.calibrated.groupby("origin"):
        live = calibrate_classification(
            history[history.origin < origin],
            _future(history[history.origin == origin]),
            min_rows=2,
        )
        pd.testing.assert_frame_equal(_future(rows), live)
    next_days = calibrate_classification(history, run.future, min_rows=2)
    assert next_days["n_calibration"].tolist() == [5, 5, 5]
    assert (next_days["calibration_end"] < next_days["origin"]).all()
