# SPDX-License-Identifier: SUL-1.0
"""Renew predictor weights on strictly new targets and release-safe folds."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.predictor_refresh import refresh_predictor

dummy = pytest.importorskip("sklearn.dummy")


def _data(start, rows):
    dates = pd.date_range(start, periods=rows)
    return pd.DataFrame(
        {
            "ds": dates,
            "available_at": dates,
            "y": np.sin(dates.day_of_year / 4) + dates.day_of_year / 10,
        }
    )


@pytest.fixture(name="source", scope="module")
def fitted_source():
    """Provides a calibrated predictor with two-step forecasts."""
    return forecast.Predictor(2, metric="mae").fit(
        _data("2020-01-01", 30),
        {"ridge": forecast.regression()},
        windows=2,
        calibration_windows=1,
    )


def test_weight_change_requires_fresh_evidence():
    """A new regime reverses the best second-lead prediction."""
    candidates = {
        name: forecast.regression(
            dummy.DummyRegressor(strategy="constant", constant=value),
            scale=False,
        )
        for name, value in (("low", 0), ("high", 100))
    }
    model = forecast.Predictor(2, metric="mae", horizon_weight=(0, 1))
    model.fit(_data("2020-01-01", 30).assign(y=0.0), candidates, windows=2)
    assert model.weights == {"low": 1, "high": 0}
    batch = _data(model.origin, 8).assign(y=[0, 100] * 3 + [0, 0])
    changed = refresh_predictor(model, batch, calibration_windows=1)
    assert changed.weights == {"low": 0, "high": 1}
    assert changed.validation_predictions().origin.min() == model.origin
    assert changed.calibration_predictions().actual.eq(0).all()
    assert changed.calibration_predictions().query(
        'model == "ensemble"'
    ).prediction.tolist() == [100, 100]
    assert model.weights == {"low": 1, "high": 0}
    assert model.origin == batch.ds.min()


def test_release_gap_excluded_before_calibration(source):
    """Releases equal to the calibration origin cannot select the blend."""
    batch = _data(source.origin, 9)
    batch.loc[6, "available_at"] = batch.ds.iloc[7]
    updated = refresh_predictor(source, batch, calibration_windows=1)
    validation = updated.validation_predictions()
    held = updated.calibration_predictions()
    assert validation.origin.min() == source.origin
    assert validation.ds.max() == batch.ds.iloc[5]
    assert validation.available_at.max() < held.origin.min()
    assert held.origin.min() == batch.ds.iloc[7]
    assert held.available_at.max() < updated.origin
    changed = batch.copy()
    changed.loc[6:, "y"] = 1000
    other = refresh_predictor(source, changed, calibration_windows=1)
    pd.testing.assert_frame_equal(validation, other.validation_predictions())
    np.testing.assert_allclose(
        held.prediction, other.calibration_predictions().prediction
    )
    assert not np.allclose(
        updated.predict().prediction, other.predict().prediction
    )


def test_insufficient_fresh_releases_cannot_reuse_older_targets(source):
    """Only the fit history may extend into the previous data."""
    batch = _data(source.origin, 8)
    batch.loc[5, "available_at"] = batch.ds.iloc[6]
    with pytest.raises(ValueError, match="6 new validation dates"):
        refresh_predictor(source, batch, calibration_windows=1)
    with pytest.raises(ValueError, match="8 new validation dates"):
        refresh_predictor(source, batch.iloc[:7], step=3)
    result = refresh_predictor(source, batch, step=3)
    assert set(result.validation_predictions().origin) == set(batch.ds[::3])
    with pytest.raises(ValueError, match="calibration_windows"):
        result.calibration_predictions()
    assert source.calibration_predictions().ds.max() < source.origin


def test_release_and_continuity_at_refit_end(source):
    """An unreleased final label or a gap must fail before any new fit."""
    batch = _data(source.origin, 8)
    before = source.predict()
    with pytest.raises(ValueError, match="Add the rows in between"):
        refresh_predictor(source, batch.iloc[1:])
    batch.loc[7, "available_at"] += pd.Timedelta(1, "D")
    with pytest.raises(ValueError, match="available_at"):
        refresh_predictor(source, batch, calibration_windows=1)
    pd.testing.assert_frame_equal(before, source.predict())


def _panel(dates):
    return pd.concat(
        [
            dates.assign(
                unique_id=name,
                store=name,
                promo=dates.ds.dt.day_of_week + i,
                known_at=dates.ds - pd.Timedelta(5, "D"),
                signal=dates.y + i,
                wt=1 + i,
            )
            for i, name in enumerate(("a", "b"))
        ],
        ignore_index=True,
    )


def test_reload_update_refresh_matches_full_run(tmp_path):
    """Checks weights, covariates, unequal lengths and repeated refreshes."""
    panel = _panel(_data("2020-01-01", 48)).iloc[4:]
    model = forecast.Predictor(
        2,
        known=("promo",),
        past=("signal",),
        categorical=("store",),
        sample_weight="wt",
        horizon_weight=(2, 1),
        metric="mae",
        direction_penalty=0.5,
    )
    recipes = {
        "direct": forecast.regression(strategy="direct"),
        "stack": forecast.regression(strategy="stacked"),
    }
    tail = panel.groupby("unique_id").cumcount(ascending=False)
    train = panel[tail >= 18]
    model.fit(train, recipes, windows=1)
    previous = model.validation_predictions()
    batch = panel[tail.between(10, 17)].iloc[::-1]
    first = refresh_predictor(model, batch, calibration_windows=1)
    path = tmp_path / "renewed.falak"
    first.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        first.calibration_predictions(), restored.calibration_predictions()
    )
    restored.update(panel[tail.between(8, 9)])
    second = refresh_predictor(
        restored, panel[tail < 8], calibration_windows=2, windows=2
    )
    assert second.validation_predictions().origin.min() == restored.origin
    pd.testing.assert_frame_equal(previous, model.validation_predictions())
    model.fit(panel, recipes, calibration_windows=2, windows=2)
    assert second.weights == model.weights
    pd.testing.assert_frame_equal(second.leaderboard(), model.leaderboard())
    pd.testing.assert_frame_equal(
        second.calibration_predictions(), model.calibration_predictions()
    )
    future = second.make_future_dataframe().assign(
        promo=1, known_at=second.origin - pd.Timedelta(1, "D")
    )
    pd.testing.assert_frame_equal(second.predict(future), model.predict(future))


def test_known_release_checked_at_validation_origin():
    """Known inputs available by the refit can still be late for a fold."""
    train = _panel(_data("2020-01-01", 30))
    model = forecast.Predictor(2, known=("promo",)).fit(
        train, {"ridge": forecast.regression()}, windows=1
    )
    batch = _panel(_data(model.origin, 6))
    batch.loc[0, "known_at"] = model.origin
    with pytest.raises(ValueError, match="known_at|available"):
        refresh_predictor(model, batch)


def test_refresh_after_transfer_uses_only_active_panel(source, tmp_path):
    """New selection and calibration replace inherited source evidence."""
    panel = _data("2020-01-01", 40).assign(unique_id="local")
    moved = source.transfer(panel[:32], use_source_calibration=True)
    original = moved.calibration_predictions()
    result = refresh_predictor(moved, panel[32:], calibration_windows=1)
    path = tmp_path / "active.falak"
    result.save(path)
    restored = forecast.Predictor.load(path)
    for frame in (
        restored.validation_predictions(),
        restored.calibration_predictions(),
    ):
        assert set(frame.unique_id) == {"local"}
        assert frame.origin.min() >= moved.origin
    pd.testing.assert_frame_equal(original, moved.calibration_predictions())
    pd.testing.assert_frame_equal(result.predict(), restored.predict())


def test_arguments(source):
    """Rejects unfitted sources and ambiguous window counts."""
    batch = _data(source.origin, 6)
    with pytest.raises(TypeError, match="Predictor"):
        refresh_predictor(None, batch)
    with pytest.raises(ValueError, match="fit"):
        refresh_predictor(forecast.Predictor(2), batch)
    for value in (-1, False, 1.2, np.timedelta64(1, "D")):
        with pytest.raises(ValueError, match="calibration_windows"):
            refresh_predictor(source, batch, calibration_windows=value)
    with pytest.raises(ValueError, match="windows"):
        refresh_predictor(source, batch, windows=False)
    with pytest.raises(ValueError, match="step"):
        refresh_predictor(source, batch, step=0)
