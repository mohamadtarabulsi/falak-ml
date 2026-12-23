# SPDX-License-Identifier: SUL-1.0
"""Verify fallback boundaries, released local inputs and saved predictors."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_recipes
from falak_ml.forecast.local_fallback import local_fallback


def _data():
    dates = pd.date_range("2024-01-01", periods=20)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["b", "a"], 20),
            "ds": dates.append(dates),
            "y": np.r_[np.arange(20), np.ones(20)],
        }
    )


def _window():
    frame = _data()
    history = frame[frame.ds.dt.day <= 16].sample(frac=1, random_state=37)
    future = frame[frame.ds.dt.day > 16].drop(columns="y").iloc[::-1]
    history.attrs["forecast_releases"] = tuple(
        history.ds + pd.Timedelta(1, "D")
    )
    history.attrs["forecast_known_at"] = tuple(
        history.ds - pd.Timedelta(1, "D")
    )
    future.attrs["forecast_origin"] = pd.Timestamp("2024-01-18")
    return history, future


def _fragile(history, future, *, freq):
    assert freq == "D"
    assert len(set(history.unique_id)) == 1
    assert history.attrs["forecast_releases"] == tuple(
        history.ds + pd.Timedelta(1, "D")
    )
    assert history.attrs["forecast_known_at"] == tuple(
        history.ds - pd.Timedelta(1, "D")
    )
    assert future.attrs["forecast_origin"] == pd.Timestamp("2024-01-18")
    # This basis is singular for the constant series alone.
    matrix = np.column_stack((np.ones(len(history)), history.y))
    slope = np.linalg.solve(matrix.T @ matrix, matrix.T @ history.y)[1]
    return future.assign(prediction=history.y.iloc[-1] + slope).iloc[::-1]


def test_ill_conditioned_series_only(caplog):
    result = local_fallback(_fragile, period=2)(*_window(), freq="D")
    np.testing.assert_allclose(result.prediction, [1] * 4 + [16] * 4)
    assert result.fallback.tolist() == ["LinAlgError"] * 4 + [None] * 4
    assert "series 'a' at 2024-01-18" in caplog.text
    assert "series 'b'" not in caplog.text


@pytest.mark.parametrize(
    "lag,expected", [(3, [13, 14, 15, 13]), (17, [15] * 4)]
)
def test_short_history(lag, expected):
    safe = local_fallback(_fragile, min_history=17, period=lag)
    result = safe(*_window(), freq="D")
    assert result.fallback.unique().tolist() == ["short_history"]
    assert result.prediction.iloc[-4:].tolist() == expected


def test_does_not_hide_misaligned_releases_or_outputs():
    safe = local_fallback(_fragile, min_history=50)
    history, future = _window()
    with pytest.raises(ValueError, match="regular time grid"):
        safe(history, future.iloc[:-1], freq="D")
    future.attrs.clear()
    with pytest.raises(ValueError, match="releases"):
        safe(history, future, freq="D")
    malformed = local_fallback(lambda *args, **kwargs: pd.DataFrame())
    with pytest.raises(ValueError, match="one prediction"):
        malformed(*_window(), freq="D")
    short = local_fallback(forecast.model("seasonal", period=20))
    with pytest.raises(ValueError):
        short(*_window(), freq="D")


def test_lazy_fit_across_predictor_round_trip(tmp_path, caplog):
    recipe = local_fallback(forecast.model("drift"), constant=True)
    predictor = forecast.Predictor(2).fit(_data(), {"safe": recipe}, windows=2)
    predictor.save(tmp_path / "archive")
    loaded = forecast.Predictor.load(tmp_path / "archive")
    caplog.clear()
    result = loaded.predict(model="safe")
    np.testing.assert_allclose(result.prediction, [1, 1, 20, 21])
    assert "constant" in caplog.text


@pytest.mark.parametrize(
    ("name", "added", "before"),
    [
        ("auto_theta", ("max_history",), {}),
        ("auto_ets", ("forms", "max_history"), {"forms": "all"}),
    ],
)
def test_files_of_version_06_open(name, added, before):
    """The settings of the model inside lack the ones that came later."""
    recipe = local_fallback(forecast.model(name, **before), period=2)
    saved = _local_recipes.encode(recipe)
    old = json.loads(json.dumps(saved))
    for setting in added:
        del old["parameters"]["model"]["parameters"][setting]
    loaded = _local_recipes.decode(old)
    assert _local_recipes.encode(loaded) == saved
    pd.testing.assert_frame_equal(
        loaded(*_window(), freq="D"), recipe(*_window(), freq="D")
    )


def test_invalid_recipe():
    with pytest.raises(TypeError):
        local_fallback(1)
    with pytest.raises(TypeError):
        local_fallback(_fragile, constant=1)
    with pytest.raises(ValueError):
        local_fallback(_fragile, period=False)
    with pytest.raises(ValueError):
        _local_recipes.encode(local_fallback(forecast.model("varima")))
    wrapped = local_fallback(forecast.model("naive"))
    with pytest.raises(TypeError):
        local_fallback(wrapped)
    data = _local_recipes.encode(wrapped)
    data["parameters"]["model"] = data.copy()
    with pytest.raises(ValueError, match="descriptor"):
        _local_recipes.decode(data)
    for broken in (None, "naive", {}, {"name": "auto_theta"}):
        data["parameters"]["model"] = broken
        with pytest.raises(ValueError, match="descriptor"):
            _local_recipes.decode(data)


def test_different_models_in_walk_forward_windows():
    safe = local_fallback(
        forecast.model("seasonal", period=7), min_history=17, period=2
    )
    result = forecast.run(
        _data(),
        {"safe": safe},
        horizon=2,
        windows=2,
        ensemble=False,
        select=False,
    )
    scored = result.backtest.query('unique_id == "b"').sort_values("ds")
    assert scored.prediction.tolist() == [14, 15, 11, 12]
    assert result.future.query('unique_id == "b"').prediction.tolist() == [
        13,
        14,
    ]
