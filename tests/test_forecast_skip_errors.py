# SPDX-License-Identifier: SUL-1.0
"""Keep a run alive when one candidate fails, whatever its error is."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml import forecast


class SolverError(Exception):
    """Stands for the error type of an outside library."""


class _Broken(base.RegressorMixin, base.BaseEstimator):
    """Predicts the mean, or fails in one chosen way."""

    def __init__(self, stage="fit", error=ValueError):
        self.stage = stage
        self.error = error

    def fit(self, design, targets):
        """Remembers the average target."""
        if self.stage == "fit":
            raise self.error("the user's reason")
        self.n_features_in_ = design.shape[1]
        self.level_ = float(np.mean(targets))
        return self

    def predict(self, design):
        """Repeats the average for each row."""
        if self.stage == "predict":
            raise self.error("the user's reason")
        return np.full(len(design), self.level_)


class _Copied(_Broken):
    """Changes a setting in its constructor, so scikit-learn can't clone it."""

    def __init__(self, sizes=(1, 2)):
        super().__init__(None)
        self.sizes = list(sizes)


def _data(n=48):
    days = np.arange(n)
    return pd.DataFrame(
        {
            "unique_id": "store",
            "ds": pd.date_range("2025-01-01", periods=n),
            "y": 30 + days / 9 + np.sin(days),
        }
    )


def _regression(estimator):
    return forecast.regression(
        estimator, lags=(1,), windows=(), ewm=(), calendar=False
    )


def _fit(model, **options):
    models = {"mine": model, "naive": forecast.model("naive")}
    return forecast.Predictor(2, metric="mae").fit(
        _data(), models, windows=2, on_error="skip", **options
    )


@pytest.mark.parametrize("stage", ["fit", "predict"])
@pytest.mark.parametrize(
    "error", [ValueError, KeyError, AttributeError, MemoryError, SolverError]
)
def test_any_error_of_a_regressor_leaves_the_others(stage, error):
    result = _fit(_regression(_Broken(stage, error)))
    assert result.weights == {"naive": 1.0}
    (failed,) = result.failed_models().to_dict("records")
    assert failed == {
        "model": "mine",
        "stage": stage,
        "error": error.__name__,
        "message": str(error("the user's reason")),
    }


def test_any_error_of_a_function_leaves_the_others():
    def lookup(*_, **__):
        return {}["store_7"]

    failed = _fit(lookup).failed_models()
    assert failed["stage"].item() == "forecast"
    assert failed["error"].item() == "KeyError"
    models = {"mine": lookup, "naive": forecast.model("naive")}
    options = dict(horizon=2, windows=2, on_error="skip")
    tuned = forecast.tune(_data(), models, holdout=1, **options)
    assert tuned.best_model == "naive"
    assert tuned.failures["error"].item() == "KeyError"


def test_a_regressor_that_cannot_be_cloned_is_skipped():
    failed = _fit(_regression(_Copied())).failed_models()
    assert failed["stage"].item() == "fit"
    assert "sizes" in failed["message"].item()


def test_a_library_error_does_not_stop_fit_quantiles():
    def broken(*_, **__):
        raise SolverError("no solution")

    result = forecast.Predictor(1).fit_quantiles(
        _data(),
        {"mine": broken, "naive": forecast.baseline_quantiles()},
        quantiles=(0.05, 0.5, 0.95),
        windows=2,
        on_error="skip",
    )
    assert result.failed_models()["error"].item() == "SolverError"
    assert "naive" in result.model_names


def test_stopping_the_program_still_works():
    with pytest.raises(KeyboardInterrupt):
        _fit(_regression(_Broken("fit", KeyboardInterrupt)))


def test_a_model_can_handle_the_error_of_another_model():
    inner = _regression(_Broken("fit", np.linalg.LinAlgError))
    backup = forecast.local_fallback(inner, period=7)
    result = _fit(backup)
    assert result.failed_models().empty
    assert result.model_names == ("mine", "naive", "ensemble")
