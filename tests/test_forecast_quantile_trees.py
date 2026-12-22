# SPDX-License-Identifier: SUL-1.0
"""Checks per-quantile boosted corrections on released rolling forecasts."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast
from falak_ml.forecast import _pooled_quantiles
from falak_ml.forecast import _quantile_trees
from falak_ml.forecast._auto_quantiles_io import _LEGACY
from falak_ml.forecast._auto_quantiles_io import _MAGIC


def _data(length=24):
    dates = pd.date_range("2025-01-01", periods=length)
    return pd.DataFrame(
        {"ds": dates, "y": 11.0, "available_at": dates + pd.Timedelta(days=2)}
    )


def _constant(value):
    def predict(history, future, *, freq):
        assert not history.empty and freq == "D"
        return pd.concat(
            [
                future.assign(prediction=value, quantile=q)
                for q in (0.9, 0.1, 0.5)
            ]
        )

    return predict


def _panel(data):
    models = {"low": _constant(1.0), "high": _constant(5.0)}
    return (
        forecast.probabilistic(data, models, horizon=2, windows=8, step=1),
        forecast.probabilistic(data, models, horizon=2),
    )


@pytest.mark.parametrize("method", ["boosted", "pooled"])
def test_correction_can_improve_on_both_candidates_with_delayed_labels(method):
    data = _data()
    options = dict(method=method, min_samples=2, by=())
    history, live = _panel(data)
    result = forecast.quantile_ensemble(history, live, **options)
    assert result.fits.n_released.tolist() == [0, 0, 0, 1, 3, 5, 7, 9, 13]
    assert result.fits.cold_start.tolist() == [True] * 4 + [False] * 5
    assert "weight" not in result.fits
    assert result.backtest.prediction.iloc[:24].eq(3.0).all()
    assert result.backtest.prediction.iloc[24:].eq(11.0).all()
    assert result.future.prediction.eq(11.0).all()
    pd.testing.assert_frame_equal(result.apply(live.iloc[::-1]), result.future)
    # Labels released exactly at the live origin or later cannot change fits.
    data.loc[22:, "y"] = -123456.0
    poisoned = forecast.quantile_ensemble(*_panel(data), **options)
    pd.testing.assert_frame_equal(result.future, poisoned.future)
    assert result.backtest.prediction.equals(poisoned.backtest.prediction)
    linear = forecast.quantile_ensemble(history, live, by=(), min_samples=2)
    assert linear.future.prediction.le(5.0).all()


@pytest.mark.parametrize("method", ["boosted", "pooled"])
def test_zero_lead_weight_excludes_rows_and_rejects_invalid_method(method):
    history, live = _panel(_data())
    options = dict(method=method, horizon_weight=(0, 2), average="macro")
    fitted = forecast.quantile_ensemble(history, live, min_samples=3, **options)
    assert fitted.future.prediction.tolist() == [3.0] * 3 + [11.0] * 3
    assert fitted.fits.groupby("horizon").n_released.max().tolist() == [0, 6]
    with pytest.raises(ValueError, match="method"):
        forecast.quantile_ensemble(history, live, method="typo")


@pytest.mark.parametrize(
    "learner",
    [_quantile_trees.QuantileTrees, _pooled_quantiles.PooledQuantiles],
)
def test_weighted_quantiles_and_transfer_to_new_levels(learner):
    levels = (0.1, 0.5, 0.9)
    base = np.arange(20, dtype=float)
    points = np.broadcast_to(base[:, None, None], (20, 3, 2))
    actual = base + np.repeat([0.0, 2.0, 4.0], [11, 7, 2])
    weight = np.repeat([1, 3, 2], [11, 7, 2])
    fitted = learner(levels).fit(points, base, actual, weight)
    result = fitted.predict(points + 50, base + 50)
    np.testing.assert_allclose(result, base[:, None] + [[50.0, 52.0, 54.0]])
    assert (np.diff(result) >= 0).all()


@pytest.mark.parametrize("method", ["boosted", "pooled"])
def test_selection_save_refresh_and_prediction(tmp_path, method):
    options = dict(
        estimator=ensemble.ExtraTreesRegressor(n_estimators=3, random_state=2),
        windows=(),
        lags=(1, 2),
    )
    models = {
        "direct": forecast.forest_quantiles(**options),
        "paths": forecast.forest_samples(samples=8, **options),
    }
    data = _data(40)
    data.y = np.arange(len(data), dtype=float) + 10
    result = forecast.auto_quantiles(
        data.iloc[:-2],
        models,
        horizon=1,
        windows=7,
        average="macro",
        min_samples=1,
        ensemble=method,
    )
    assert result.selected_model == "quantile_ensemble"
    path = tmp_path / f"{method}.falak"
    result.save(path)
    other = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(result.future, other.future)
    pd.testing.assert_frame_equal(result.fits, other.fits)
    pd.testing.assert_frame_equal(
        other.predict_quantiles(data), result.predict_quantiles(data)
    )
    pd.testing.assert_frame_equal(
        other.refresh(data).validation, result.refresh(data).validation
    )
    path.write_bytes(path.read_bytes().replace(_MAGIC, _LEGACY))
    with pytest.raises(ValueError, match="legacy ensemble"):
        forecast.AutoQuantiles.load(path)


def test_pooled_median_learns_from_upper_tail_on_unseen_scales():
    # Only a tail changes. Neither candidate's median predicts the sign.
    base = np.arange(200, dtype=float)
    sign = np.tile([-1.0, 1.0], 100)
    offsets = np.tile([[-4.0, 0.0, 2.0]], (base.size, 1))
    offsets[:, 2] += sign
    points = base[:, None, None] + offsets[:, :, None]
    fitted = _pooled_quantiles.PooledQuantiles((0.1, 0.5, 0.9))
    fitted.fit(points, base, base + sign, None)
    scales = np.tile([0.25, 0.25, 50.0, 50.0], 50)
    center = base[::-1] - 40
    live = center[:, None, None] + offsets[:, :, None] * scales[:, None, None]
    forecast_median = fitted.predict(live, center)[:, 1]
    np.testing.assert_allclose(
        (forecast_median - center) / scales, sign, atol=0.01
    )
