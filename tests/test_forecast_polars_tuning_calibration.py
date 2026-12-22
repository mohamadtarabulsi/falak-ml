# SPDX-License-Identifier: SUL-1.0
"""Calibrate a selected model with reserved, released Polars outcomes."""

import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")


def _history():
    return pl.DataFrame(
        dict(
            unique_id=["north"] * 80,
            ds=range(80),
            y=[i + i % 5 for i in range(80)],
            available_at=range(80),
        )
    )


@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("refit", [True, 2])
def test_reuse_matches_disjoint_refits(monkeypatch, asymmetric, refit):
    """The reused forecasts reproduce a fresh calibration with no new fit."""
    settings = dict(freq=1, horizon=[1, 3], refit=refit, lags=[1, 5])
    options = dict(level=0.6, calibration_window=5, asymmetric=asymmetric)
    result = forecast.tune_polars(
        _history().lazy(),
        {"baseline": DummyRegressor(), "ridge": Ridge()},
        windows=3,
        holdout=7,
        **settings,
    )
    assert result.best_model == "ridge"
    expected = forecast.calibrate_polars(
        _history(), {"ridge": Ridge()}, windows=7, **settings, **options
    )

    def unexpected_fit(*args, **kwargs):
        del args, kwargs
        pytest.fail("Calibration refitted an estimator")

    monkeypatch.setattr(Ridge, "fit", unexpected_fit)
    actual = result.calibrate(**options)
    assert actual.asymmetric == asymmetric
    assert actual.errors.height == 10
    testing.assert_frame_equal(actual.errors, expected.errors)
    testing.assert_frame_equal(actual.predict(), expected.predict())


def test_overlap_and_delayed_label(tmp_path):
    """Thin origins from the end and check release times before saving."""
    data = _history().with_columns(
        available_at=pl.when(pl.col("ds") == 79)
        .then(80)
        .otherwise(pl.col("ds"))
    )
    result = forecast.auto_polars(
        data,
        freq=1,
        families=["ridge"],
        strategies=["direct"],
        horizon=3,
        windows=3,
        holdout=9,
        step=2,
        lags=[2, 5],
        refit=False,
    )
    calibrated = result.calibrate(level=0.5, asymmetric=True)
    assert (calibrated.windows, calibrated.step) == (5, 4)
    assert calibrated.errors["origin"].unique().sort().to_list() == [
        61,
        65,
        69,
        73,
        77,
    ]
    assert calibrated.errors["ds"].max() == 78
    retained = result.holdout_predictions.filter(
        ((77 - pl.col("origin")) % 4 == 0) & pl.col("y").is_not_null()
    ).sort("ds")
    assert calibrated.errors["signed_error"].to_list() == pytest.approx(
        (retained["y"] - retained["prediction"]).to_list()
    )
    future = calibrated.predict()
    assert future["n_calibration"].to_list() == [5, 5, 4]
    testing.assert_frame_equal(
        future.select(result.fitted.predict().columns), result.fitted.predict()
    )
    path = tmp_path / "selected.falak"
    calibrated.save(path)
    restored = forecast.CalibratedPolars.load(path)
    testing.assert_frame_equal(restored.errors, calibrated.errors)
    many = restored.predict(levels=[0.5, 0.9])
    assert many.filter(level=0.9)["lower"].null_count() == 3
    testing.assert_frame_equal(many.filter(level=0.5).drop("level"), future)


def test_no_selection_residuals():
    """Do not silently reuse labels that helped select the winner."""
    result = forecast.tune_polars(_history(), freq=1, horizon=1, windows=5)
    with pytest.raises(ValueError, match="holdout"):
        result.calibrate(level=0.5)


def test_sparse_calibration_and_invalid_options():
    """Keep point forecasts when a single origin cannot support the target."""
    result = forecast.tune_polars(
        _history(), freq=1, horizon=2, windows=3, holdout=2, step=1
    )
    calibrated = result.calibrate()
    assert calibrated.windows == 1
    assert calibrated.predict()["lower"].null_count() == 2
    for bad in (
        dict(level=None),
        dict(level=1.0),
        dict(calibration_window=0),
        dict(asymmetric="yes"),
    ):
        with pytest.raises(ValueError):
            result.calibrate(**bad)


def test_later_model_updates_preserve_tuning_cutoff(tmp_path):
    """An update cannot shift the original holdout schedule on disk."""
    result = forecast.tune_polars(
        _history(), {"ridge": Ridge()}, freq=1, horizon=3, windows=3, holdout=4
    )
    expected = result.calibrate(level=0.5)
    new_data = pl.DataFrame(
        dict(unique_id=["north"], ds=[80], y=[104], available_at=[80])
    )
    result.fitted.update(new_data)
    calibrated = result.calibrate(level=0.5)
    path = tmp_path / "tuned.falak"
    calibrated.save(path)
    restored = forecast.CalibratedPolars.load(path)
    testing.assert_frame_equal(restored.errors, expected.errors)
    testing.assert_frame_equal(restored.predict(), expected.predict())
    restored.update(new_data)
    updated = result.fitted.predict()
    testing.assert_frame_equal(
        restored.predict().select(updated.columns), updated
    )
