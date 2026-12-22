# SPDX-License-Identifier: SUL-1.0
"""Optuna selection against a chronological validation slice."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("optuna")


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2024-02-01", periods=50), "y": range(50)}
    )


@pytest.mark.parametrize("direction", [False, True])
def test_objective_ties_and_holdout_calls(direction):
    calls = [[], [], [], []]
    observed = []

    def suggest(trial):
        observed.append([item.value for item in trial.study.trials[:-1]])
        value = [46, 100, 47, 47][trial.number]
        fixed = trial.suggest_int("value", value, value)

        def predict(history, future, *, freq):
            assert freq == "D"
            calls[trial.number].append(history.ds.max())
            return future.assign(prediction=fixed)

        return predict

    result = forecast.tune(
        _data(),
        horizon=1,
        windows=3,
        holdout=2,
        suggest=suggest,
        trials=4,
        direction=direction,
    )
    # Validation truths are 45, 46 and 47. The last known levels are
    # 44, 45 and 46. The constant 46 misses the third move.
    winner = "trial-3" if direction else "trial-1"
    assert result.best_model == winner
    assert result.best_params == {"value": 47 if direction else 46}
    assert result.parameters["trial-2"] == {"value": 100}
    assert observed[-1] == pytest.approx(
        [1 / 3, 0, 0] if direction else [2 / 3, 54, 1]
    )
    assert [len(items) for items in calls] == (
        [3, 3, 5, 3] if direction else [5, 3, 3, 3]
    )
    assert result.predictions.model.unique().tolist() == [winner]
    assert result.holdout.n.item() == 2
    assert result.predictions.origin.min() == result.cutoff


def test_seeded_search_ignores_late_labels_and_overlapping_leads():
    data = _data()
    data["available_at"] = pd.date_range("2024-02-02", periods=50)

    def suggest(trial):
        return forecast.model(
            "ridge",
            strategy=trial.suggest_categorical(
                "strategy", ["direct", "recursive"]
            ),
            lags=[1, trial.suggest_int("lag", 2, 7)],
            estimator_kwargs={
                "alpha": trial.suggest_float("alpha", 1e-2, 10, log=True)
            },
        )

    args = dict(
        horizon=3,
        step=1,
        windows=4,
        holdout=2,
        suggest=suggest,
        seed=np.int64(40),
        trials=np.int64(6),
    )
    result = forecast.tune(data, **args)
    assert result.cutoff == data.ds.iloc[46]
    assert result.validation.n.tolist() == [6] * 6
    settings = result.best_params
    assert set(settings) == {"strategy", "lag", "alpha"}
    assert len({row["alpha"] for row in result.parameters.values()}) > 1
    data.loc[45:, "y"] = -999
    changed = forecast.tune(data, **args)
    assert result.parameters == changed.parameters
    assert result.best_model == changed.best_model
    pd.testing.assert_frame_equal(result.validation, changed.validation)
    assert changed.holdout.mae.item() > result.holdout.mae.item()


def test_unreleased_validation_does_not_feed_sampler():
    data = _data()
    data["available_at"] = pd.date_range("2024-02-05", periods=50)
    seen = []

    def suggest(trial):
        seen.append(trial.number)
        return forecast.seasonal(period=1)

    with pytest.raises(ValueError, match="No validation labels"):
        forecast.tune(data, horizon=1, windows=4, holdout=1, suggest=suggest)
    assert seen == [0]


def test_invalid_candidate_aborts_search():
    with pytest.raises(ValueError, match="trial-1"):
        forecast.tune(
            _data(), horizon=1, windows=2, holdout=1, suggest=lambda trial: None
        )
