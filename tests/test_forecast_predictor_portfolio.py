# SPDX-License-Identifier: SUL-1.0
"""Independent validation, weighting and calibration for tuned families."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml import forecast
from falak_ml.forecast.predictor_portfolio import tune_portfolio


def _history():
    time = np.arange(88, dtype=float)
    return pd.DataFrame(
        {
            "unique_id": "store",
            "ds": pd.date_range("2025-01-01", periods=len(time)),
            "y": time + 4 * np.sin(time),
        }
    )


def _fixed(value):
    return forecast.regression(
        DummyRegressor(strategy="constant", constant=value),
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


def test_family_replay_and_archive(tmp_path):
    """The same winners fitted by hand give identical out-of-fold weights."""
    data = _history()
    template = forecast.Predictor(2, metric="mae", horizon_weight=(1, 2))
    result = tune_portfolio(
        data,
        template,
        trials=4,
        windows=2,
        ensemble_windows=3,
        calibration_windows=3,
        validation_refit=2,
        seed=41,
    )
    assert result.predictor is not template
    assert tuple(result.winners) == ("ridge", "extra_trees")
    assert result.failures.empty and result.search is None
    assert set(result.validation.n) == {4}
    assert result.validation.groupby("family").size().tolist() == [2, 2]
    best = result.validation.drop_duplicates("family")
    assert best.set_index("family").model.to_dict() == result.winners
    result.best_params["ridge"].clear()
    proposals = forecast.auto_search(
        ("ridge", "extra_trees"), differences=False
    )
    hand = template.fit(
        data,
        {key: proposals.replay(row) for key, row in result.best_params.items()},
        windows=3,
        calibration_windows=3,
        validation_refit=2,
    )
    pd.testing.assert_frame_equal(
        hand.validation_predictions(),
        result.predictor.validation_predictions(),
    )
    destination = tmp_path / "families.falak"
    result.predictor.save(destination)
    restored = forecast.Predictor.load(destination)
    pd.testing.assert_frame_equal(
        hand.predict_quantiles(quantiles=(0.25, 0.75)),
        restored.predict_quantiles(quantiles=(0.25, 0.75)),
    )
    pd.testing.assert_frame_equal(
        hand.predict(), restored.refit_full().predict()
    )


def test_release_embargo_between_stages():
    """Late observations immediately before each stage stay out of selection."""
    data = _history()
    data["available_at"] = data.ds
    for index in (78, 83):
        data.loc[index, "available_at"] = data.ds[index] + pd.Timedelta(
            hours=36
        )

    def run(history):
        return tune_portfolio(
            history,
            forecast.Predictor(2, metric="mae"),
            families=forecast.auto_search(
                ("ridge", "lasso"), differences=False
            ),
            windows=2,
            ensemble_windows=2,
            calibration_windows=2,
            trials=2,
        )

    initial = run(data)
    # Calibration starts at 84. Row 83 is still unavailable. Weighting
    # therefore starts at 79 and row 78 is also unavailable at its start.
    altered = data.copy()
    altered.loc[78:, "y"] += 100
    second = run(altered)
    pd.testing.assert_frame_equal(initial.validation, second.validation)
    assert initial.best_params == second.best_params
    early = forecast.tune_predictor(
        data.iloc[:78],
        forecast.Predictor(2, metric="mae"),
        suggest=forecast.auto_search(("ridge", "lasso"), differences=False),
        windows=2,
        trials=2,
    )
    pd.testing.assert_frame_equal(
        initial.validation.drop(columns="family"), early.validation
    )
    assert not initial.predictor.validation_predictions().equals(
        second.predictor.validation_predictions()
    )
    altered = data.copy()
    altered.loc[83:, "y"] += 500
    third = run(altered)
    pd.testing.assert_frame_equal(
        initial.predictor.validation_predictions(),
        third.predictor.validation_predictions(),
    )


def test_independent_studies_and_direction():
    """Trial numbering starts at zero within each family."""
    pytest.importorskip("optuna")
    data = _history()
    data["y"] = np.arange(len(data), dtype=float)

    def constant(trial):
        return _fixed((85, 95)[trial.number])

    def select(direction):
        return tune_portfolio(
            data,
            forecast.Predictor(1, metric="mae", direction=direction),
            families={"a": constant, "b": constant},
            windows=1,
            ensemble_windows=1,
            trials=4,
        )

    assert select(False).winners == {"a": "trial-1", "b": "trial-2"}
    assert select(True).winners == {"a": "trial-3", "b": "trial-4"}


def test_search_budget_can_leave_unvisited_families():
    result = tune_portfolio(
        _history(), forecast.Predictor(1), trials=4, time_limit=1e-20
    )
    assert result.search.stopped_by == "time_limit"
    assert result.search.completed == 1
    assert result.winners == {"ridge": "trial-1"}


def test_skip_only_failing_trials():
    pytest.importorskip("optuna")
    result = tune_portfolio(
        _history(),
        forecast.Predictor(1),
        families={
            "invalid": lambda _: _fixed(None),
            "good": lambda _: _fixed(5),
        },
        trials=2,
        on_error="skip",
    )
    assert result.failures.model.tolist() == ["trial-1"]
    assert result.winners == {"good": "trial-2"}
    assert result.predictor.predict().prediction.item() == 5


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"families": forecast.auto_search()}, "differences=False"),
        ({"families": False}, "families"),
        ({"families": {}}, "models"),
        ({"families": {"ensemble": _fixed}}, "reserved"),
        ({"trials": 1}, "at least one"),
        ({"seed": -1}, "seed"),
        ({"ensemble_windows": 88}, "before ensemble_windows"),
        ({"ensemble_windows": False}, "ensemble_windows"),
        ({"windows": 0}, "windows"),
        ({"calibration_windows": -1}, "calibration_windows"),
    ],
)
def test_invalid_workflows(kwargs, message):
    with pytest.raises((ValueError, TypeError), match=message):
        tune_portfolio(_history(), forecast.Predictor(1), **kwargs)


def test_template_required():
    with pytest.raises(TypeError, match="template"):
        tune_portfolio(_history(), None)
