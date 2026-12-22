# SPDX-License-Identifier: SUL-1.0
"""Check deployed blends, release cutoffs and resumable live journals."""

import json
import zipfile

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.live_predictor import LivePredictor


def _data():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=60),
            "y": [0, 1] * 20 + [1] * 20,
        }
    )


def _fit(**kwargs):
    return forecast.Predictor(2, metric="mae").fit(
        _data()[:40],
        {"one": forecast.seasonal(1), "two": forecast.seasonal(2)},
        windows=2,
        **kwargs,
    )


def test_issued_blend_stays_frozen_after_weights_change():
    data = _data()
    original = _fit()
    live = LivePredictor(original, ensemble_size=1)
    assert live.forecasts.empty and live.updates.empty
    assert live.weights == {"one": 0.0, "two": 1.0}
    issued = live.predict()
    pd.testing.assert_frame_equal(issued, original.predict())
    issued["prediction"] = 100
    with pytest.raises(ValueError, match="already issued"):
        live.predict()
    assert live.update(data[40:41]) is live
    assert live.weights == original.weights
    assert live.forecasts.actual.isna().sum() == 3
    with pytest.raises(ValueError, match="complete live"):
        live.leaderboard()

    live.predict()
    live.update(data[41:42])
    assert live.weights == {"one": 1.0, "two": 0.0}
    assert original.origin == data.ds[40]
    assert original.weights == {"one": 0.0, "two": 1.0}
    scores = live.leaderboard().set_index("model")
    assert scores.n.tolist() == [2, 2, 2]
    assert scores.mae.to_dict() == {"one": 0, "two": 0.5, "ensemble": 0.5}
    rows = live.forecasts
    prior = rows[(rows.model == "ensemble") & (rows.origin == data.ds[40])]
    assert prior.prediction.tolist() == [0.0, 1.0]
    assert prior.available_at.dt.normalize().tolist() == list(data.ds[40:42])


def test_no_forecast_means_no_training_evidence():
    data = _data()
    live = LivePredictor(_fit(), min_windows=2, max_windows=2, refit_every=2)
    live.update(data[40:43])
    assert live.forecasts.empty
    for start in (43, 45, 47):
        live.predict()
        live.update(data[start : start + 2])
    decisions = live.updates.drop_duplicates("origin")
    assert decisions.windows.tolist() == [0, 0, 2, 2]
    assert decisions.refit.tolist() == [False, True, False, True]
    assert live.leaderboard().n.tolist() == [6, 6, 6]


def test_update_rejects_unreleased_target_and_keeps_pending_issue():
    data = _data()
    live = LivePredictor(_fit(), refit_every=1)
    live.predict()
    pending = live.forecasts
    with pytest.raises(ValueError):
        live.update(data[40:42].assign(available_at=data.ds[42]))
    assert live.origin == data.ds[40] and live.updates.empty
    pd.testing.assert_frame_equal(pending, live.forecasts)
    live.update(data[40:43].assign(available_at=data.ds[42]))
    assert live.forecasts.available_at.eq(data.ds[42]).all()
    assert live.updates.refit.all()


def test_feature_releases_and_real_refit_schedule(tmp_path):
    data = _data().assign(x=range(60))
    data["known_at"] = data.ds - pd.Timedelta(days=3)
    panel = pd.concat(
        [data.assign(unique_id=key) for key in ("second", "first")]
    )
    before = panel[panel.index < 40]
    predictor = forecast.Predictor(2, known=("x",)).fit(
        before,
        {"ridge": forecast.regression()},
        windows=1,
    )
    live = LivePredictor(predictor, refit_every=2)
    for i in (40, 41, 42):
        future = panel[panel.index.isin((i, i + 1))].drop(columns="y")
        with pytest.raises(ValueError):
            live.predict(future.assign(known_at=live.origin))
        pd.testing.assert_frame_equal(
            live.predict(future), predictor.predict(future)
        )
        live.update(panel[panel.index == i])
        predictor.update(panel[panel.index == i], refit=i == 41)
    assert live.updates.refit.tolist() == [False, True, False]
    assert live.leaderboard().n.tolist() == [8, 8]
    path = tmp_path / "ridge"
    live.save(path)
    copy = LivePredictor.load(path)
    pd.testing.assert_frame_equal(copy.forecasts, live.forecasts)
    future = panel[panel.index.isin((43, 44))].drop(columns="y")
    pd.testing.assert_frame_equal(live.predict(future), copy.predict(future))


def test_resume_in_middle_of_overlap(tmp_path):
    live = LivePredictor(_fit(), max_windows=1, refit_every=3)
    data = _data()
    for i in range(40, 43):
        live.predict()
        live.update(data[i : i + 1])
    live.predict()
    path = tmp_path / "live"
    live.save(path)
    restored = LivePredictor.load(path)
    with pytest.raises(ValueError, match="already issued"):
        restored.predict()
    for item in (restored, live):
        item.update(data[43:46])
    assert restored.weights == live.weights
    pd.testing.assert_frame_equal(restored.updates, live.updates)
    pd.testing.assert_frame_equal(restored.forecasts, live.forecasts)
    pd.testing.assert_frame_equal(restored.predict(), live.predict())


def test_invalid_arguments_and_calibration():
    with pytest.raises(TypeError, match="fitted"):
        LivePredictor(None)
    with pytest.raises(ValueError, match="calibration"):
        LivePredictor(_fit(calibration_windows=1))
    predictor = _fit()
    for kwargs in (
        {"min_windows": 2, "max_windows": 1},
        {"refit_every": False},
        {"ensemble_size": 10001},
        {"max_windows": 0},
        {"min_windows": 1.5},
    ):
        with pytest.raises(ValueError):
            LivePredictor(predictor, **kwargs)


def test_tampered_live_decisions(tmp_path):
    live = LivePredictor(_fit())
    live.predict()
    live.update(_data()[40:42])
    live.predict()
    path = tmp_path / "live"
    live.save(path)
    with zipfile.ZipFile(path) as archive:
        payload = archive.read("journal.json")
        nested = archive.read("predictor.falak")
    for record, change in (
        (0, {"predictions": [0.0] * 5 + [1.0]}),
        (1, {"predictions": [0.0]}),
        (1, {"counts": {"two": 1}}),
        (1, {"windows": 0}),
        (1, {"origin": "2024-01-01"}),
        (1, {"origin": "2025-01-01"}),
        (1, {"refit": True}),
    ):
        meta = json.loads(payload)
        meta["events"][record].update(change)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("journal.json", json.dumps(meta))
            archive.writestr("predictor.falak", nested)
        with pytest.raises(ValueError, match="Invalid predictor archive"):
            LivePredictor.load(path)
