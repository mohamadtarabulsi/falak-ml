# SPDX-License-Identifier: SUL-1.0
"""Selective full-history refits keep validation evidence and votes intact."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.predictor_refit import refit_predictor

pytest.importorskip("sklearn")


def _series(name="a", periods=80):
    time = np.arange(periods)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2023-01-01", periods=periods),
            "y": time / 4 + np.sin(time / 3),
        }
    )


def _ridge():
    return forecast.regression(lags=(1,), windows=(), scale=False)


def _fresh(data):
    return forecast.Predictor(2).fit_single(data, _ridge()).predict()


@pytest.fixture(scope="module", name="selected")
def _selected():
    return forecast.Predictor(2, metric="mae").fit(
        _series(),
        models={"a": _ridge(), "b": forecast.model("naive")},
        windows=2,
        ensemble_size=1,
    )


def test_fit_state_and_single(tmp_path):
    source = forecast.Predictor(2)
    assert not source.is_fit
    with pytest.raises(ValueError, match="Call fit"):
        _ = source.model_best
    with pytest.raises(ValueError, match="Call fit"):
        refit_predictor(source)
    source.fit_single(_series(), _ridge(), name="base")
    assert source.is_fit and source.model_best == "base"
    result = refit_predictor(source)
    assert source.model_best == "base"
    assert result.model_names == ("base_FULL", "ensemble")
    assert result.leaderboard().empty
    result.save(tmp_path / "fit")
    restored = forecast.Predictor.load(tmp_path / "fit")
    assert restored.is_fit and restored.model_best == "base_FULL"
    pd.testing.assert_frame_equal(restored.predict(), source.predict())


def test_excluding_validation_winner(selected):
    winner = selected.model_best
    assert winner == selected.leaderboard().model.iloc[0]
    assert winner in ("a", "b")
    other = "a" if winner == "b" else "b"
    result = refit_predictor(selected, models=other)
    assert result.model_best == winner
    assert result.weights == {winner: 1, other + "_FULL": 0}
    pd.testing.assert_frame_equal(result.predict(), selected.predict())
    pd.testing.assert_frame_equal(
        result.predict(model=winner), selected.predict(model=winner)
    )
    assert selected.model_names == ("a", "b", "ensemble")
    voted = refit_predictor(selected, models="ensemble", suffix="_new")
    assert voted.weights == {winner + "_new": 1, other: 0}
    assert voted.model_best == winner + "_new"


def test_partial_refit_after_update(tmp_path):
    data = _series(periods=90)
    data.loc[80:, "y"] = np.arange(10) * 40
    source = forecast.Predictor(2, metric="mae").fit(
        data.iloc[:80],
        models={"r": _ridge(), "other": _ridge()},
        windows=(2, 1, 1),
        calibration_windows=10,
        ensemble_size=2,
    )
    source.update(data.iloc[80:89])
    before = source.predict(model="r")
    result = refit_predictor(source, models=["r"])
    actual = result.predict(model="r_FULL").prediction
    assert not np.allclose(actual, before.prediction)
    np.testing.assert_allclose(actual, _fresh(data.iloc[:89]).prediction)
    np.testing.assert_allclose(
        result.predict(model="other").prediction, before.prediction
    )
    pd.testing.assert_frame_equal(source.predict(model="r"), before)
    for reports in ("validation_predictions", "calibration_predictions"):
        original = getattr(source, reports)()
        expected = original.replace({"model": {"r": "r_FULL"}})
        pd.testing.assert_frame_equal(getattr(result, reports)(), expected)
    assert all("r" not in row for row in result.ensemble_stages().counts)
    assert all("r" not in row for row in result.ensemble_stages().base_votes)
    assert set(result.fit_summary().model) == set(result.model_names)
    path = tmp_path / "stages"
    result.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        restored.predict_intervals(level=0.5),
        result.predict_intervals(level=0.5),
    )
    result.update(data.iloc[89:])
    assert source.origin != result.origin


def test_refit_on_target_does_not_retrain_fixed_projection(tmp_path):
    original = _series()
    source = forecast.Predictor(2).fit(
        original,
        models={"r": _ridge(), "frozen": forecast.pretrained("weekly")},
        windows=2,
        calibration_windows=5,
    )
    target = _series("b")
    target["y"] = (-1.0) ** np.arange(len(target)) * 20
    active = source.transfer(target, use_source_calibration=True)
    result = refit_predictor(active)
    expected = _fresh(target).prediction
    assert not np.allclose(active.predict(model="r").prediction, expected)
    np.testing.assert_allclose(
        result.predict(model="r_FULL").prediction, expected
    )
    np.testing.assert_array_equal(
        result.predict(model="frozen_FULL").prediction,
        active.predict(model="frozen").prediction,
    )
    result.save(tmp_path / "transfer")
    restored = forecast.Predictor.load(tmp_path / "transfer")
    np.testing.assert_allclose(
        restored.predict(model="r_FULL").prediction, expected
    )
    pd.testing.assert_frame_equal(
        restored.predict_intervals(level=0.5),
        result.predict_intervals(level=0.5),
    )
    with pytest.raises(ValueError):
        restored.transfer(original)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"models": "missing"},
        {"models": ("a", "a")},
        {"models": []},
        {"suffix": " "},
        {"suffix": 3},
    ],
)
def test_bad_requests_unchanged(selected, kwargs):
    with pytest.raises(ValueError):
        refit_predictor(selected, **kwargs)
    assert selected.model_names == ("a", "b", "ensemble")


def test_collision():
    source = forecast.Predictor(2).fit(
        _series(),
        models={"r": _ridge(), "r_FULL": _ridge()},
        windows=1,
    )
    with pytest.raises(ValueError, match="collide"):
        refit_predictor(source, models="r")
