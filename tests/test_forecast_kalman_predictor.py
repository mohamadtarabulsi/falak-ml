# SPDX-License-Identifier: SUL-1.0
"""Exercise fixed observation models inside saved rolling predictors."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_recipes as recipes


def _system(series=("z", "a"), width=2):
    return forecast.KalmanSystem(
        series=series,
        transition=[[1.0]],
        observation=[[1.0], [0.5]][:width],
        process_cov=[[0.1]],
        observation_cov=np.diag([0.3, 0.2][:width]),
        initial_mean=[0.0],
        initial_cov=[[1.0]],
    )


def _history(length=12):
    values = np.arange(length, dtype=float) + 10
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "z"], length),
            "ds": np.tile(pd.date_range("2024-01-01", periods=length), 2),
            "y": np.concatenate([values * 0.5, values]),
        }
    )


def test_rolling_fit_uses_both_signals_in_matrix_order(tmp_path):
    """Cross-check the saved predictor against direct state filtering."""
    rows = _history()
    system = _system()
    recipe = forecast.kalman(system=system)
    predictor = forecast.Predictor(2).fit(
        rows[rows.ds < "2024-01-11"], {"stores": recipe}, windows=3
    )
    validation = predictor.validation_predictions().query("model == 'stores'")
    assert validation.origin.nunique() == 3
    for origin, part in validation.groupby("origin"):
        signals = rows[rows.ds < origin].pivot(
            index="ds", columns="unique_id", values="y"
        )
        trace = system.filter(signals[["z", "a"]].to_numpy())
        mean, _ = trace.predict(2)
        for index, key in enumerate(system.series):
            observed = part[part.unique_id == key].sort_values("ds")
            np.testing.assert_allclose(observed.prediction, mean[:, index])
    path = tmp_path / "stores.fv"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(predictor.predict(), restored.predict())
    restored.update(rows[rows.ds >= "2024-01-11"])
    result = restored.predict()
    direct = recipe(rows, result[["unique_id", "ds"]], freq="D")
    np.testing.assert_allclose(result.prediction, direct.prediction)


def test_fixed_observations_bind_to_names():
    """Reject mismatches before issuing a transferred predictor."""
    recipe = forecast.kalman(system=_system())
    fit = forecast.Predictor(1).fit(_history(), {"m": recipe}, windows=2)
    new = _history().replace({"unique_id": {"a": "new", "z": "other"}})
    with pytest.raises(ValueError, match="Panel IDs"):
        fit.transfer(new)


def test_scalar_system_and_default_trend_have_distinct_minima():
    """Fixed parameters need one measurement, a trend needs three."""
    data = _history(2).query("unique_id == 'a'")
    predictor = forecast.Predictor(1)
    with pytest.raises(ValueError, match="at least 3 released rows"):
        predictor.fit(data, {"m": forecast.kalman()}, windows="auto")
    system = _system(series=None, width=1)
    recipe = forecast.kalman(system=system)
    fitted = predictor.fit(data, {"m": recipe}, windows="auto")
    direct = recipe(data, fitted.make_future_dataframe(), freq="D")
    np.testing.assert_allclose(fitted.predict().prediction, direct.prediction)
    info = forecast.model_capabilities("kalman", system=system)
    assert info.predictor and info.persistence
    assert info.minimum_history(1) == 1


def test_only_bound_point_models_enter_the_archive():
    """Use the constructor's covariance checks on load."""
    assert not recipes.is_local(forecast.kalman_samples(system=_system()))
    assert not recipes.is_local(
        forecast.kalman_samples(system=_system(), quantiles=(0.2, 0.8))
    )
    assert not recipes.is_local(forecast.kalman(system=_system(series=None)))
    saved = recipes.encode(forecast.kalman(system=_system()))
    saved["parameters"]["system"]["observation_cov"][0][0] = -1.0
    with pytest.raises(ValueError, match="Invalid local forecast descriptor"):
        recipes.decode(saved)
