# SPDX-License-Identifier: SUL-1.0
"""Check joint ranking, release-safe point calibration and archive recovery."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast


def _data():
    path = Path(__file__).parents[1] / "examples" / "daily.csv"
    return pd.read_csv(path, parse_dates=["ds"])


def _forest():
    return dict(
        estimator=ensemble.ExtraTreesRegressor(n_estimators=3, random_state=1),
        windows=(),
        lags=(1, 2),
    )


def _check_losses(rows, board):
    """Calculate value and sign errors independently of Falak's scoring."""
    for item in board.itertuples():
        medians = rows.loc[
            (rows["model"] == item.model) & (rows["quantile"] == 0.5)
        ]
        weights = np.take([1, 0, 2], medians.horizon.to_numpy() - 1)
        pred = medians.prediction.to_numpy()
        truth = medians.actual.to_numpy()
        base = medians.reference.to_numpy()
        error = np.sqrt(np.average((pred - truth) ** 2, weights=weights))
        wrong = np.sign(pred - base) != np.sign(truth - base)
        assert item.loss == pytest.approx(
            error + 10 * np.average(wrong, weights=weights)
        )


def test_joint_ranking_and_replay(tmp_path):
    """Joint selection can choose a different winner from pinball alone."""
    data = _data()
    train, test = data.iloc[:-6], data.iloc[-6:]
    predictor = forecast.Predictor(
        3, horizon_weight=(1, 0, 2), metric="rmse", direction_penalty=10
    )
    result = predictor.fit_quantiles(
        train,
        {
            "native": forecast.forest_quantiles(**_forest()),
            "paths": forecast.forest_samples(samples=8, **_forest()),
        },
        point_models={
            "last": forecast.seasonal(1),
            "week": forecast.seasonal(7),
        },
        windows=3,
        step=2,
        calibration_windows=7,
        rank_by="point",
        min_samples=1,
    )
    assert result.model_names == (
        "native",
        "paths",
        "last",
        "week",
        "quantile_ensemble",
    )
    assert result.model_best == result.leaderboard.model.iat[0]
    assert (
        result.model_best
        != result.leaderboard.nsmallest(1, "pinball").model.iat[0]
    )
    assert result.leaderboard.loss.is_monotonic_increasing
    assert result.leaderboard.n.eq(12).all()
    _check_losses(result.validation, result.leaderboard)
    _check_losses(result.predictions(test), result.evaluate(test))
    assert set(result.evaluate(test, by=("horizon",)).horizon) == {1, 3}
    target = tmp_path / "native.falak"
    result.save(target)
    restored = forecast.AutoQuantiles.load(target)
    for field in ("validation", "leaderboard", "future", "fits"):
        pd.testing.assert_frame_equal(
            getattr(result, field), getattr(restored, field)
        )
    for name in result.model_names:
        issued = result.predict_quantiles(model=name)
        pd.testing.assert_frame_equal(
            issued, restored.predict_quantiles(train, model=name)
        )
        median = issued.loc[issued["quantile"] == 0.5].drop(columns="quantile")
        pd.testing.assert_frame_equal(
            median.reset_index(drop=True), restored.predict(model=name)
        )
    pd.testing.assert_frame_equal(
        result.evaluate(test), restored.evaluate(test)
    )
    with pytest.raises(ValueError, match="Unknown quantile model"):
        restored.predict(model="unseen")


def _delayed(data):
    return forecast.auto_quantiles(
        data,
        {},
        point_models={"last": forecast.seasonal(1)},
        horizon=(1, 3),
        windows=2,
        step=1,
        calibration_windows=12,
    )


def test_signed_residuals_before_release():
    """Reconstruct each interval from earlier origins and delayed releases."""
    data = _data().query("unique_id == 'east'").reset_index(drop=True)
    data["available_at"] = data.ds + pd.Timedelta(1, "D")
    result = _delayed(data)
    assert set(result.validation.horizon) == {1, 3}
    issued = pd.concat([result.validation, result.future])
    values = data.set_index("ds").y
    day = pd.Timedelta(1, "D")
    for row in issued.itertuples():
        # The most recent reported value is two days before each origin.
        # The latest historical forecast started three days before live.
        last = min(row.origin - day, result.future.origin.iat[0] - 3 * day)
        errors = sorted(
            values.loc[t + (row.horizon - 1) * day] - values.loc[t - 2 * day]
            for t in pd.date_range(end=last, periods=12)
            if t + row.horizon * day < row.origin
        )
        choose = math.floor if row.quantile < 0.5 else math.ceil
        index = choose((len(errors) + 1) * row.quantile) - 1
        expected = values.loc[row.origin - 2 * day] + errors[index]
        assert row.prediction == pytest.approx(expected)
    data.loc[data.index[-1], "y"] = 999_999
    updated = _delayed(data)
    for field in ("validation", "leaderboard", "future"):
        pd.testing.assert_frame_equal(
            getattr(updated, field), getattr(result, field)
        )


def test_partial_failure_and_refresh(tmp_path):
    """A live failure excludes even the successfully predicted history."""
    data = _data()
    train = data.iloc[:-4]
    cutoff = train.ds.max() + pd.Timedelta(1, "D")

    def fails_late(history, future, *, freq):
        if future.ds.min() == cutoff:
            raise RuntimeError("cannot issue")
        return forecast.forest_quantiles(**_forest())(
            history, future, freq=freq
        )

    options = dict(
        models={"incomplete": fails_late},
        point_models={
            "ridge": forecast.regression(lags=(1, 2), windows=()),
            "forest": forecast.regression(**_forest()),
            "bad": forecast.seasonal(200),
        },
        windows=2,
        rank_by="point",
        calibration_windows=5,
    )
    predictor = forecast.Predictor(1)
    with pytest.raises(RuntimeError, match="cannot issue"):
        predictor.fit_quantiles(train, **options)
    result = predictor.fit_quantiles(train, **options, on_error="skip")
    assert set(result.model_names) == {"ridge", "forest", "quantile_ensemble"}
    assert set(result.validation.model) == set(result.model_names)
    failed = result.failed_models().set_index("model")
    assert failed.at["incomplete", "stage"] == "predict"
    assert failed.at["incomplete", "message"] == "cannot issue"
    assert failed.at["bad", "stage"] == "fit"
    path = tmp_path / "recovered.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    updated = restored.refresh(data)
    assert updated.future.origin.min() > result.future.origin.min()
    assert "score" in updated.leaderboard
    pd.testing.assert_frame_equal(
        updated.failed_models(), result.failed_models()
    )
    pd.testing.assert_frame_equal(
        updated.leaderboard, result.refresh(data).leaderboard
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"rank_by": "other"}, "rank_by"),
        ({"rank_by": "point", "quantiles": (0.2, 0.8)}, "median"),
        ({"on_error": "ignore"}, "on_error"),
        ({"models": {"last": forecast.forest_quantiles()}}, "distinct names"),
        ({"calibration_windows": 0}, "calibration_windows"),
        ({"calibration_windows": 1}, "calibration errors"),
        ({"calibration_windows": 1, "on_error": "skip"}, "All quantile"),
    ],
)
def test_invalid_competition(options, message):
    settings = {"models": {}, "point_models": {"last": forecast.seasonal(1)}}
    settings.update(options)
    with pytest.raises(ValueError, match=message):
        forecast.Predictor(1).fit_quantiles(_data(), windows=1, **settings)


def test_archive_metadata(tmp_path):
    """Invalid calibration or ranking metadata fails even with a new digest."""
    result = forecast.Predictor(1).fit_quantiles(
        _data(),
        {},
        point_models={"weekly": forecast.seasonal(7)},
        windows=1,
        rank_by="point",
        calibration_windows=5,
    )
    path = tmp_path / "archive"
    result.save(path)
    header, body = path.read_bytes().split(b"\n", 1)
    for field in ("windows", "weights", "failures"):
        payload = json.loads(body[32:])
        if field == "windows":
            payload["models"]["weekly"]["windows"] = -1
        elif field == "weights":
            payload["management"]["objective"]["horizon_weight"] = [0]
        else:
            payload["management"]["failures"] = {"weekly": {}}
        blob = json.dumps(payload).encode()
        path.write_bytes(header + b"\n" + hashlib.sha256(blob).digest() + blob)
        with pytest.raises(ValueError):
            forecast.AutoQuantiles.load(path)
