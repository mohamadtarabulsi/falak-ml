# SPDX-License-Identifier: SUL-1.0
"""Release boundaries and out-of-sample behavior of automatic combinations."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=50),
            "y": np.arange(50, dtype=float),
        }
    )


def _constant(value, calls):
    def predict(history, future, *, freq):
        assert freq == "D"
        calls.append(history.ds.max())
        return future.iloc[::-1].assign(prediction=value)

    return predict


def test_blend_retains_best_prefix_and_refits_only_members():
    calls = []
    unused = []
    models = {
        "low": _constant(2, calls),
        "high": _constant(4, []),
        "far": _constant(11, unused),
    }
    data = _data().assign(y=3)
    result = forecast.auto_forecast(
        data, models, horizon=2, windows=4, holdout=3, ensemble_size=7
    )
    assert result.weights == {"low": 0.5, "high": 0.5}
    assert len(calls) == 8
    assert len(unused) == 4
    assert result.validation.model.iloc[0] == "blend"
    assert result.holdout.mae.item() == 0
    assert (result.future.prediction == 3).all()
    assert result.backtest.origin.min() == result.cutoff
    assert len(result.backtest) == 6
    models.clear()
    result.weights.clear()
    live = forecast.predict(data, {"reuse": result.model}, horizon=1)
    assert live.prediction.item() == 3
    with pytest.raises(ValueError, match="cutoff"):
        forecast.predict(data.iloc[:22], {"reuse": result.model}, horizon=1)


def test_overlapping_leads_with_delay_cannot_select_using_holdout():
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(1, unit="D")
    models = {"low": _constant(42, []), "high": _constant(60, [])}
    options = dict(horizon=3, step=1, windows=4, holdout=2)
    first = forecast.auto_forecast(data, models, **options)
    assert first.cutoff == data.ds.iloc[46]
    assert first.validation.n.tolist() == [6, 6, 6]
    assert first.holdout.n.item() == 6
    assert first.backtest.bridge.eq(1).all()
    data.loc[45:, "y"] = -1e6
    other = forecast.auto_forecast(data, models, **options)
    pd.testing.assert_frame_equal(first.validation, other.validation)
    assert first.weights == other.weights
    assert other.holdout.mae.item() > 1e5


def test_single_winner_can_prioritize_direction():
    models = {"near": _constant(44, []), "far": _constant(60, [])}
    options = dict(horizon=1, windows=3, holdout=2, ensemble_size=1, level=None)
    first = forecast.auto_forecast(_data(), models, **options)
    other = forecast.auto_forecast(_data(), models, direction=True, **options)
    assert first.weights == {"near": 1}
    assert other.weights == {"far": 1}
    assert other.holdout.miss_rate.item() == 0
    assert "lower" not in other.future


def test_tie_favors_first_and_preserves_flat_value():
    data = _data().assign(y=0.1)
    models = {"z": _constant(0.1, []), "a": _constant(0.1, [])}
    result = forecast.auto_forecast(
        data, models, horizon=2, windows=2, holdout=2, direction=True
    )
    assert result.weights == {"z": 1}
    assert result.holdout.n_misses.item() == 0


@pytest.mark.parametrize("preset", ["fast", "balanced", "comprehensive"])
def test_presets(preset):
    if preset == "comprehensive":
        pytest.importorskip("torch")
    result = forecast.auto_forecast(
        _data(),
        horizon=1,
        windows=2,
        holdout=1,
        direction=True,
        season=5,
        preset=preset,
        max_history=35,
    )
    assert "direction" in set(result.validation.model)
    assert ("forest" in set(result.validation.model)) == (preset != "fast")
    assert ("gru" in set(result.validation.model)) == (
        preset == "comprehensive"
    )
    assert sum(result.weights.values()) == pytest.approx(1)
    assert result.validation.mae.min() <= 1e-6
    assert result.future.n_train.item() == 35


@pytest.mark.parametrize(
    "args, message",
    [
        ({"models": {"blend": _constant(1, [])}}, "reserved"),
        ({"preset": "slow"}, "preset"),
        ({"models": {}, "preset": "balanced"}, "either"),
        ({"models": {}}, "map"),
        ({"ensemble_size": True}, "ensemble_size"),
        ({"season": 0}, "season"),
        ({"direction": 1}, "boolean"),
    ],
)
def test_invalid_configuration(args, message):
    with pytest.raises(ValueError, match=message):
        forecast.auto_forecast(_data(), horizon=1, windows=2, holdout=1, **args)


def test_no_released_trials():
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(4, unit="D")
    with pytest.raises(ValueError, match="No validation labels"):
        forecast.auto_forecast(data, horizon=2, windows=2, holdout=1)
