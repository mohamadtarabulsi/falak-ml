# SPDX-License-Identifier: SUL-1.0
"""Compare value, direction and combined objectives on identical forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2024-01-01", periods=50), "y": np.arange(50.0)}
    )


def _constant(value):
    def predict(history, future, *, freq):
        assert len(history) and freq == "D"
        return future.assign(prediction=value)

    return predict


_MODELS = {"near": _constant(44), "far": _constant(60)}


@pytest.mark.parametrize(
    "penalty,winner", [(0, "near"), (10, "near"), (15, "far")]
)
def test_penalty_tradeoff_and_holdout(penalty, winner):
    """A costlier directional miss can justify a larger absolute error."""
    data = _data()
    options = dict(horizon=1, windows=3, holdout=2, direction_penalty=penalty)
    fit = forecast.auto_forecast(
        data, _MODELS, ensemble_size=1, level=None, **options
    )
    tuned = forecast.tune(data, _MODELS, **options)
    assert fit.weights == {winner: 1.0}
    assert tuned.best_model == winner
    board = fit.validation.set_index("model")
    assert board.loc["near", "mae"] == pytest.approx(2.0)
    assert board.loc["near", "loss"] == pytest.approx(2.0 + penalty)
    assert board.loc["far", "loss"] == pytest.approx(14.0)
    assert board.loc["far", "direction_accuracy"] == 1.0
    data.loc[48:, "y"] = -1e5
    changed = forecast.auto_forecast(
        data, _MODELS, ensemble_size=1, level=None, **options
    )
    pd.testing.assert_frame_equal(changed.validation, fit.validation)
    assert changed.weights == fit.weights
    assert changed.holdout.loss.iat[0] > 1e5


@pytest.mark.parametrize("penalty,expected", [(0, 44), (15, 60)])
def test_live_and_report(penalty, expected):
    """Rolling selection uses the cost recorded in the report."""
    result = forecast.run(
        _data(),
        _MODELS,
        horizon=1,
        windows=3,
        ensemble=False,
        select=True,
        direction_penalty=penalty,
        level=None,
    )
    assert result.future.query("model == 'auto'").prediction.item() == expected
    board = result.leaderboard
    assert board.loss.is_monotonic_increasing
    np.testing.assert_allclose(
        board.loss, board.mae + penalty * board.miss_rate
    )
    assert f"plus {penalty} times the miss rate" in forecast.report(result)


def test_smape_handles_zeros_scales_and_signs():
    """No NaN for two zeros or overflow for a large finite denominator."""
    frame = pd.DataFrame(
        {
            "model": "m",
            "actual": [0.0, 0.0, -1.0, 1e308],
            "prediction": [0.0, 1.0, 1.0, 9e307],
        }
    )
    board = forecast.scores(frame, smape=True)
    assert board.smape.item() == pytest.approx((400 + 200 / 19) / 4)
    frame["actual"] *= 1e-250
    frame["prediction"] *= 1e-250
    assert forecast.scores(frame, smape=True).smape.item() == pytest.approx(
        board.smape.item()
    )


def test_normalized_loss_and_reconciliation():
    """Recomputed scores preserve sMAPE and the cost per error."""
    result = forecast.run(
        _data(),
        _MODELS,
        horizon=1,
        windows=3,
        metric="smape",
        direction_penalty=20,
        ensemble=False,
        level=None,
    )
    board = result.leaderboard
    np.testing.assert_allclose(board.loss, board.smape + 20 * board.miss_rate)
    assert "sMAPE" in forecast.report(result)
    assert board.loss.is_monotonic_increasing


@pytest.mark.parametrize(
    "options",
    [
        {"direction": True, "direction_penalty": 0.0},
        {"direction_penalty": True},
        {"direction_penalty": -0.5},
        {"direction_penalty": np.nan},
        {"direction_penalty": np.inf},
        {"direction_penalty": "1.3"},
        {"metric": "accuracy"},
        {"metric": []},
    ],
)
def test_invalid_objectives(options):
    with pytest.raises(ValueError, match="metric|direction"):
        forecast.run(_data(), _MODELS, horizon=1, windows=3, **options)
