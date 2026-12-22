# SPDX-License-Identifier: SUL-1.0
"""Check Gaussian fitted bands against independent sample statistics."""

import numpy as np
import pytest
from scipy import stats
from sklearn import dummy, linear_model

from falak_ml import forecast
from falak_ml.forecast import _polars_bands

pl = pytest.importorskip("polars")


def _panel():
    dates = np.r_[0:24, 7:24]
    return pl.DataFrame(
        {
            "ds": dates,
            "y": dates**2 + np.sin(dates),
            "unique_id": [11] * 24 + [7] * 17,
        }
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_levels(strategy):
    """Each residual distribution uses one model, series and lead."""
    prepared = forecast.preprocess_polars(
        _panel().lazy(),
        strategy=strategy,
        freq=1,
        horizon=[1, 3],
        differences=1,
        lags=[1],
        scale=True,
    )
    fitted = prepared.fit(
        {"linear": linear_model.Ridge(), "mean": dummy.DummyRegressor()},
        fitted=True,
    )
    original = fitted.fitted_values()
    levels = [0.9, 0.5]
    rows = fitted.fitted_values(levels=levels)
    assert rows["level"].to_list() == levels * original.height
    assert rows.filter(level=0.5).select(original.columns).equals(original)
    assert prepared.fitted_values(fitted, levels=levels).equals(rows)
    if strategy == "recursive":
        with pytest.raises(ValueError, match="horizon"):
            fitted.fitted_values(horizon=3)
        rows = prepared.fitted_values(
            fitted, levels=levels, steps=3, horizon=[1, 3]
        )
    else:
        assert fitted.fitted_values(levels=levels, horizon=[3]).equals(
            rows.filter(horizon=3)
        )
        assert fitted.fitted_values(levels=levels, horizon=2).equals(
            rows.filter(horizon=1)
        )
    groups = rows.partition_by("model", "unique_id", "horizon", "level")
    assert len(groups) == 2 * 2 * 2 * len(levels)
    for group in groups:
        errors = (group["actual"] - group["prediction"]).to_numpy()
        scale = errors.std(ddof=1)
        radius = scale * stats.norm.ppf(0.5 + group["level"][0] / 2)
        assert group["n_residuals"].to_list() == [len(errors)] * len(errors)
        np.testing.assert_allclose(group["residual_scale"], scale)
        point = group["prediction"].to_numpy()
        np.testing.assert_allclose(group["upper"], point + radius)
        np.testing.assert_allclose(group["lower"], point - radius)
    assert original.equals(fitted.fitted_values())


def test_small_groups():
    """One target date is insufficient to estimate residual variation."""
    fitted = forecast.fit_polars(
        _panel(), freq=1, horizon=2, lags=[1], keep_last_n=1, fitted=True
    )
    values = fitted.fitted_values(levels=[0.8])
    assert values["n_residuals"].to_list() == [1] * 4
    assert values["residual_scale"].null_count() == 4
    assert values["lower"].null_count() == 4
    assert values["upper"].null_count() == 4


def test_constant_and_extreme_scales():
    """Avoid underflow or overflow from squaring unscaled residuals."""
    data = pl.DataFrame(
        {
            "unique_id": ["a"] * 3,
            "model": ["dummy"] * 3,
            "horizon": [1] * 3,
            "prediction": [0.0] * 3,
            "actual": [-1.0, 0.0, 1.0],
        }
    )
    for scale in [0.0, 1e-200, 1e200]:
        rows = data.with_columns(actual=pl.col("actual") * scale)
        result = _polars_bands.gaussian(rows, [0.95, np.nextafter(1.0, 0.0)])
        assert result["residual_scale"].to_list() == [scale] * 6
        assert result["upper"].is_finite().all()
        assert (result["lower"] == -result["upper"]).all()
    rows = data.with_columns(actual=pl.col("actual") * 1e308)
    with pytest.raises(ValueError, match="exceed"):
        _polars_bands.gaussian(rows, [0.95])


def test_invalid_arguments():
    """Check requested horizons and distinct probability levels."""
    fitted = forecast.fit_polars(
        _panel(), horizon=[2, 4], freq=1, lags=[1], fitted=True
    )
    for horizon in [1, [1], [3], 5, [4, 2], [2, 2], [], True, 0, "2"]:
        with pytest.raises(ValueError):
            fitted.fitted_values(horizon=horizon)
    for levels in [[], [0.2, 0.2], [1], [0], [np.nan], 0.5, ["0.5"]]:
        with pytest.raises(ValueError, match="levels"):
            fitted.fitted_values(levels=levels)


def test_categorical_training_bands():
    """Use the retained predictions, preserving the categorical encoding."""
    panel = _panel().with_columns(region=pl.col("unique_id").cast(pl.String))
    fitted = forecast.fit_categorical_polars(
        panel,
        freq=1,
        lags=[1],
        horizon=2,
        categorical=["region"],
        static=["region"],
        fitted=True,
    )
    bands = fitted.fitted_values(horizon=[2], levels=[0.8])
    assert bands.equals(fitted.model.fitted_values(horizon=[2], levels=[0.8]))
    assert bands["lower"].is_finite().all()
