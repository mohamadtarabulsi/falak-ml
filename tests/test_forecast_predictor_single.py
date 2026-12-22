# SPDX-License-Identifier: SUL-1.0
"""Exercise deployment of a chosen model without a selection step."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

linear = pytest.importorskip("sklearn.linear_model")


def _history(size=65, name="a"):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2025-01-01", periods=size),
            "y": np.sin(np.arange(size)) + np.arange(size) / 7,
        }
    )


def test_fit_once_skips_rolling_validation(monkeypatch):
    """Count actual solver calls and compare to a single-candidate search."""
    calls = []
    ridge_fit = linear.Ridge.fit

    def count(model, *args, **kwargs):
        calls.append(model)
        return ridge_fit(model, *args, **kwargs)

    monkeypatch.setattr(linear.Ridge, "fit", count)
    recipe = forecast.regression(linear.Ridge())
    direct = forecast.Predictor(3).fit_single(_history(), recipe, name="ridge")
    assert len(calls) == 1
    assert direct.weights == {"ridge": 1.0}
    assert direct.search_report is None
    assert direct.leaderboard().empty
    assert direct.validation_predictions().empty
    summary = direct.fit_summary()
    assert summary.model.tolist() == ["ridge"]
    assert summary.validation_seconds.isna().all()
    assert summary.calibration_seconds.isna().all()
    assert summary.refit_seconds.ge(0).all()
    assert "mae" not in summary
    with pytest.raises(ValueError, match="calibration_windows"):
        direct.predict_intervals()
    selected = forecast.Predictor(3).fit(
        _history(), {"ridge": recipe}, windows=3
    )
    assert len(calls) == 5
    pd.testing.assert_frame_equal(direct.predict(), selected.predict())


@pytest.mark.parametrize("windows", [0, 10])
def test_round_trip_with_optional_calibration(tmp_path, windows):
    """Intervals use genuine held-out predictions even without a ranking."""
    direct = forecast.Predictor(2).fit_single(
        _history(), forecast.regression(), calibration_windows=windows
    )
    path = tmp_path / "orders.zip"
    direct.save(path)
    restored = forecast.Predictor.load(path)
    assert restored.leaderboard().empty
    pd.testing.assert_frame_equal(restored.fit_summary(), direct.fit_summary())
    pd.testing.assert_frame_equal(restored.predict(), direct.predict())
    if windows:
        evidence = restored.calibration_predictions()
        assert evidence.origin.nunique() == windows
        assert evidence.model.unique().size == 2
        assert evidence.ds.max() == _history().ds.max()
        assert restored.fit_summary().calibration_seconds.ge(0).all()
        pd.testing.assert_frame_equal(
            direct.predict_intervals(), restored.predict_intervals()
        )
    observation = _history(66).tail(1)
    restored.update(observation)
    assert restored.predict().ds.min() == _history(67).ds.max()
    restored.refit_full()
    fresh = forecast.Predictor(2).fit_single(
        _history(66), forecast.regression()
    )
    pd.testing.assert_frame_equal(restored.predict(), fresh.predict())


def test_transfer_without_selection(tmp_path):
    fitted = forecast.Predictor(3).fit_single(_history(), forecast.regression())
    with pytest.raises(ValueError, match="precede"):
        fitted.transfer(_history(42, name="b"))
    adapted = fitted.transfer(_history(70, name="b").tail(42))
    path = tmp_path / "transferred.zip"
    adapted.save(path)
    restored = forecast.Predictor.load(path)
    assert restored.predict().unique_id.tolist() == ["b"] * 3
    assert fitted.predict().unique_id.tolist() == ["a"] * 3
    assert restored.validation_predictions().empty


def test_short_history_and_atomic_failure():
    """A chosen baseline needs only enough data for its own forecast."""
    recipe = forecast.model("naive")
    data = _history(3)
    direct = forecast.Predictor(5).fit_single(data, recipe)
    before = direct.predict()
    np.testing.assert_allclose(before.prediction, data.y.iat[-1])
    with pytest.raises(ValueError):
        direct.fit_single(data, recipe, calibration_windows=10)
    with pytest.raises(ValueError):
        direct.fit_single(data, recipe, name="ensemble")
    with pytest.raises((TypeError, ValueError)):
        direct.fit_single(data, recipe, calibration_windows=True)
    pd.testing.assert_frame_equal(direct.predict(), before)


def test_staggered_forecasts_use_their_own_issue_dates(tmp_path):
    data = pd.concat([_history(50), _history(60, "b")], ignore_index=True)
    fitted = forecast.StaggeredPredictor(forecast.Predictor(2)).fit_single(
        data, forecast.regression(), name="ridge"
    )
    assert fitted.leaderboard().empty
    assert fitted.validation_predictions().empty
    assert fitted.fit_summary().model.tolist() == ["ridge"] * 2
    starts = fitted.predict().groupby("unique_id").ds.min()
    assert (
        starts.to_dict()
        == (data.groupby("unique_id").ds.max() + pd.Timedelta(1, "D")).to_dict()
    )
    path = tmp_path / "staggered.zip"
    fitted.save(path)
    rebuilt = forecast.StaggeredPredictor.load(path)
    pd.testing.assert_frame_equal(fitted.predict(), rebuilt.predict())


def test_cannot_disguise_a_search_as_a_single_fit(tmp_path):
    fitted = forecast.Predictor(2).fit(
        _history(),
        {"ridge": forecast.regression(), "last": forecast.model("naive")},
        windows=2,
    )
    path = tmp_path / "fitted.zip"
    fitted.save(path)
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    metadata = json.loads(files["predictor.json"])
    metadata["validation"] = {"mode": "single"}
    files["predictor.json"] = json.dumps(metadata).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    with pytest.raises(ValueError, match="single-model"):
        forecast.Predictor.load(path)
