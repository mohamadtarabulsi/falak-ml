# SPDX-License-Identifier: SUL-1.0
"""Verifies trial selection and deployment under managed validation."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml import forecast
from falak_ml.forecast.predictor_tuning import tune_predictor


def _data():
    """Builds a daily series with a nontrivial weekly component."""
    time = np.arange(80, dtype=float)
    return pd.DataFrame(
        {
            "unique_id": "store",
            "ds": pd.date_range("2025-01-01", periods=len(time)),
            "y": time + 5 * np.cos(time),
        }
    )


def _dummy(estimator):
    return forecast.regression(
        estimator,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


def test_replay_winner_and_restore(tmp_path):
    """The selected recipe reproduces forecasts and held-out residuals."""
    data = _data()
    template = forecast.Predictor(2, metric="mae", horizon_weight=(1, 2))
    search = forecast.auto_search("ridge", differences=False)
    settings = dict(windows=3, calibration_windows=3, validation_refit=2)
    result = tune_predictor(
        data, template, suggest=search, trials=4, seed=4, **settings
    )
    assert len(result.validation) == len(result.parameters) == 4
    assert result.best_model == result.validation.at[0, "model"]
    assert result.search is None
    original = result.best_params
    original.clear()
    assert result.best_params
    hand = template.fit(
        data, {result.best_model: search.replay(result.best_params)}, **settings
    )
    assert result.predictor is not template
    pd.testing.assert_frame_equal(
        hand.validation_predictions(),
        result.predictor.validation_predictions(),
    )
    expected = hand.predict_quantiles(quantiles=(0.25, 0.75))
    pd.testing.assert_frame_equal(
        expected, result.predictor.predict_quantiles(quantiles=(0.25, 0.75))
    )
    path = tmp_path / "winner.falak"
    result.predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        expected, restored.predict_quantiles(quantiles=(0.25, 0.75))
    )
    pd.testing.assert_frame_equal(
        hand.predict(), restored.refit_full().predict()
    )


def test_excludes_calibration_targets_from_search():
    """Moving the last six values changes neither ranks nor trial proposals."""
    data = _data()

    def run(frame):
        return tune_predictor(
            frame,
            forecast.Predictor(2, metric="mae"),
            trials=3,
            windows=3,
            calibration_windows=3,
        )

    expected = run(data)
    data.loc[74:, "y"] += 1000
    actual = run(data)
    assert actual.parameters == expected.parameters
    pd.testing.assert_frame_equal(expected.validation, actual.validation)
    assert not actual.predictor.predict().equals(expected.predictor.predict())


# The last values arrive early, so few past dates count.
@pytest.mark.filterwarnings("ignore:A model learns from fewer")
def test_delayed_refit_matches_hand_schedule():
    """Each fitted mean is frozen until the next scheduled refit."""
    pytest.importorskip("optuna")
    data = _data()
    data["y"] = np.arange(80, dtype=float)
    data["available_at"] = [value + pd.Timedelta(36, "h") for value in data.ds]
    data.loc[78:, "available_at"] = data.ds[78:]
    result = tune_predictor(
        data,
        forecast.Predictor(1),
        suggest=lambda _: _dummy(DummyRegressor()),
        trials=1,
        validation_refit=2,
        cutoffs=data.ds[68:72].tolist(),
    )
    rows = result.predictor.validation_predictions()
    selected = rows.loc[rows.model == result.best_model]
    np.testing.assert_allclose(selected.reference, [66, 67, 68, 69])
    np.testing.assert_allclose(selected.prediction, [33.5, 33.5, 34.5, 34.5])


def test_direction_beats_distance_then_uses_mae():
    """Direction breaks the close flat forecast and MAE ranks the up moves."""
    pytest.importorskip("optuna")
    data = _data()
    data["y"] = np.arange(80, dtype=float)

    def suggest(trial):
        value = (69, 200, 90)[trial.number]
        return _dummy(DummyRegressor(strategy="constant", constant=value))

    def select(direction):
        return tune_predictor(
            data,
            forecast.Predictor(1, metric="mae", direction=direction),
            suggest=suggest,
            trials=3,
            cutoffs=[data.ds[70]],
        )

    assert select(False).best_model == "trial-1"
    assert select(True).best_model == "trial-3"


@pytest.mark.parametrize(
    "limits, count, reason",
    [
        ({"time_limit": 1e-30}, 1, "time_limit"),
        ({"patience": 1}, 2, "patience"),
    ],
)
def test_budget_and_tie_order(limits, count, reason, tmp_path):
    """Search completes the last started trial and retains the first tie."""
    pytest.importorskip("optuna")
    result = tune_predictor(
        _data(),
        forecast.Predictor(1),
        suggest=lambda _: forecast.regression(),
        trials=5,
        windows=2,
        **limits,
    )
    assert result.search.completed == count
    assert result.search.stopped_by == reason
    assert result.best_model == "trial-1"
    path = tmp_path / "budget.falak"
    result.predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        result.predictor.predict(), restored.predict()
    )


def test_default_uses_feature_roles():
    """Weighted direct designs honor past and lead-specific known features."""
    data = _data()
    data["clouds"] = np.sin(data.y)
    data["plan"] = data.index % 7
    data["known_at"] = data.ds.min() - pd.Timedelta(1, "D")
    data["weight"] = data.index + 1
    predictor = forecast.Predictor(
        2,
        known=("plan",),
        past=("clouds",),
        sample_weight="weight",
        known_by_horizon={1: ("plan",), 2: ()},
    )
    result = tune_predictor(data, predictor, trials=2, windows=2)
    assert len(result.validation) == 2


def test_function_may_difference_the_target():
    """Reaches what auto_search leaves out and replays the same forecast."""
    optuna = pytest.importorskip("optuna")
    data = _data()
    template = forecast.Predictor(2, metric="mae")
    space = forecast.auto_search("extra_trees", differences=False)

    def suggest(trial):
        recipe = space(trial)
        lag = trial.suggest_categorical("difference", [0, 1])
        return forecast.transform(recipe, differences=lag) if lag else recipe

    result = tune_predictor(data, template, suggest=suggest, trials=6)
    tried = {row["difference"] for row in result.parameters.values()}
    assert tried == {0, 1}
    # Trees cannot forecast beyond the largest value that they saw.
    assert result.best_params["difference"] == 1
    winner = suggest(optuna.trial.FixedTrial(result.best_params))
    pd.testing.assert_frame_equal(
        template.fit_single(data, winner).predict().drop(columns="model"),
        result.predictor.predict().drop(columns="model"),
    )
    with pytest.raises(ValueError, match=r"forecast\.transform\(recipe, diff"):
        tune_predictor(data, template, suggest=forecast.auto_search())


def test_validation_and_atomicity():
    """Invalid search settings and failed trials leave the template intact."""
    data = _data()
    template = forecast.Predictor(1).fit_single(data, forecast.regression())
    expected = template.predict()
    with pytest.raises(TypeError, match="Predictor"):
        tune_predictor(data, None)
    for seed in [-1, True, 2**32]:
        with pytest.raises(ValueError, match="seed"):
            tune_predictor(data, template, seed=seed)
    with pytest.raises(TypeError, match="suggest"):
        tune_predictor(data, template, suggest=2)
    with pytest.raises(ValueError, match="differences"):
        tune_predictor(data, template, suggest=forecast.auto_search())
    short = tune_predictor(data.head(4), template, windows=2, trials=1)
    assert short.best_params["lags"] == "last"
    with pytest.raises(ValueError, match="Insufficient released history"):
        tune_predictor(data.head(3), template, windows=2, trials=1)
    pd.testing.assert_frame_equal(expected, template.predict())
