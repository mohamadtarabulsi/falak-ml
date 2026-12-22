# SPDX-License-Identifier: SUL-1.0
"""Validation-only failure isolation for chronological searches."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml import forecast


class _LateFailure(DummyRegressor):
    """Fail after the first fold has already supplied valid predictions."""

    def __init__(self, threshold=75):
        super().__init__()
        self.threshold = threshold

    def fit(self, X, y, sample_weight=None):
        if len(y) >= self.threshold:
            raise RuntimeError("estimator\nran out of iterations")
        return super().fit(X, y, sample_weight=sample_weight)


def _broken(threshold=75):
    return forecast.regression(
        _LateFailure(threshold),
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


def _proposal(trial):
    return _broken() if trial.number == 1 else forecast.regression()


@pytest.fixture(name="panel")
def _panel():
    return pd.DataFrame(
        {
            "unique_id": "store",
            "ds": pd.date_range("2020-01-01", periods=80),
            "y": np.arange(80, dtype=float),
        }
    )


def _tune(data, models=None, **kwargs):
    return forecast.tune(
        data, models, horizon=2, windows=3, holdout=1, **kwargs
    )


def test_skip_partial_candidate_only(panel):
    models = {"broken": _broken(), "good": forecast.regression()}
    with pytest.raises(RuntimeError, match="estimator"):
        _tune(panel, models)
    expected = _tune(panel, {"good": models["good"]})
    actual = _tune(panel, models, on_error="skip")
    assert expected.failures.empty
    assert actual.failures.to_dict("records") == [
        {
            "model": "broken",
            "stage": "fit",
            "error": "RuntimeError",
            "message": "estimator ran out of iterations",
        }
    ]
    pd.testing.assert_frame_equal(actual.validation, expected.validation)
    pd.testing.assert_frame_equal(actual.predictions, expected.predictions)


def test_non_regression_errors(panel):
    def broken(history, future, *, freq):
        raise ArithmeticError("invalid model")

    result = _tune(
        panel, {"bad": broken, "good": forecast.regression()}, on_error="skip"
    )
    assert result.failures.stage.item() == "forecast"
    with pytest.raises(ValueError, match="No model completed.*invalid model"):
        _tune(panel, {"bad": broken}, on_error="skip")


def test_input_checks_remain_strict(panel):
    good = forecast.regression()
    with pytest.raises(ValueError, match="on_error"):
        _tune(panel, on_error=True)
    with pytest.raises(ValueError, match="on_error"):
        forecast.tune_predictor(panel, forecast.Predictor(2), on_error="pass")
    with pytest.raises(ValueError):
        _tune(panel.drop(columns="y"), {"good": good}, on_error="skip")


def test_a_malformed_table_is_a_failed_candidate(panel):
    models = {"bad": lambda *_, **__: None, "good": forecast.regression()}
    with pytest.raises(ValueError, match="got None instead of a DataFrame"):
        _tune(panel, models)
    result = _tune(panel, models, on_error="skip")
    assert result.best_model == "good"
    failed = result.failures.set_index("model").loc["bad"]
    assert failed["stage"] == "forecast"
    assert "got None instead of a DataFrame" in failed["message"]


@pytest.mark.parametrize("managed", (False, True))
def test_optuna_failure_preserves_successful_replay(panel, managed, tmp_path):
    pytest.importorskip("optuna")

    def run(**kwargs):
        if managed:
            return forecast.tune_predictor(
                panel, forecast.Predictor(2), windows=3, **kwargs
            )
        return _tune(panel, **kwargs)

    with pytest.raises(RuntimeError, match="estimator"):
        run(suggest=_proposal, trials=3)
    result = run(suggest=_proposal, trials=4, patience=1, on_error="skip")
    assert result.search.completed == 2
    assert result.search.stopped_by == "patience"
    assert list(result.parameters) == ["trial-1", "trial-3"]
    assert result.best_model == "trial-1"
    assert result.failures.model.item() == "trial-2"
    if managed:
        path = tmp_path / "snapshot"
        result.predictor.save(path)
        restored = forecast.Predictor.load(path)
        pd.testing.assert_frame_equal(restored.failed_models(), result.failures)
        pd.testing.assert_frame_equal(
            restored.predict(), result.predictor.predict()
        )
    with pytest.raises(ValueError, match="No model completed.*trial-1"):
        run(suggest=lambda _: _broken(), trials=1, on_error="skip")


def test_winner_failure_always_raises(panel):
    with pytest.raises(RuntimeError, match="estimator"):
        _tune(panel, {"late": _broken(77)}, on_error="skip")
    pytest.importorskip("optuna")
    with pytest.raises(RuntimeError, match="estimator"):
        forecast.tune_predictor(
            panel,
            forecast.Predictor(2),
            windows=3,
            suggest=lambda _: _broken(79),
            trials=1,
            on_error="skip",
        )


def test_blend_uses_complete_candidates_only(panel):
    def run(models, **options):
        return forecast.auto_forecast(
            panel,
            models,
            horizon=2,
            windows=3,
            holdout=1,
            level=None,
            **options,
        )

    models = {"broken": _broken(), "good": forecast.regression()}
    with pytest.raises(RuntimeError, match="estimator"):
        run(models)
    expected = run({"good": models["good"]})
    actual = run(models, on_error="skip", patience=1)
    assert actual.failures.model.item() == "broken"
    assert actual.weights == expected.weights == {"good": 1.0}
    assert actual.search.completed == 1
    pd.testing.assert_frame_equal(actual.validation, expected.validation)
    pd.testing.assert_frame_equal(actual.backtest, expected.backtest)
    pd.testing.assert_frame_equal(actual.future, expected.future)
