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


class _Odd(_Broken):
    """Changes its predictions with the given function."""

    def __init__(self, change):
        super().__init__(None)
        self.change = change

    def predict(self, design):
        """Returns something other than one number per row."""
        return self.change(super().predict(design))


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


def _tune(model):
    models = {"mine": model, "naive": forecast.model("naive")}
    options = dict(horizon=2, windows=2, holdout=1, on_error="skip")
    return forecast.tune(_data(), models, **options)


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
    tuned = _tune(lookup)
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


def test_fit_quantiles_lists_every_model_when_all_fail():
    def broken(*_, **__):
        raise SolverError("no solution")

    message = (
        r"All quantile candidates failed\. "
        r"'mine' failed in fit with SolverError: no solution; "
        r"'other' failed in fit with SolverError: no solution"
    )
    with pytest.raises(ValueError, match=message):
        forecast.Predictor(1).fit_quantiles(
            _data(),
            {"mine": broken, "other": broken},
            windows=2,
            on_error="skip",
        )


def test_stopping_the_program_still_works():
    with pytest.raises(KeyboardInterrupt):
        _fit(_regression(_Broken("fit", KeyboardInterrupt)))


def test_a_model_can_handle_the_error_of_another_model():
    inner = _regression(_Broken("fit", np.linalg.LinAlgError))
    backup = forecast.local_fallback(inner, period=7)
    result = _fit(backup)
    assert result.failed_models().empty
    assert result.model_names == ("mine", "naive", "ensemble")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda values: values * np.nan, "2 missing among 2 values"),
        (lambda values: values / 0, "2 infinite among 2 values"),
        (lambda values: values[:-1], "shape (1,) instead of (2,)"),
        (lambda values: values[:, None], "shape (2, 1) instead of (2,)"),
        (lambda values: values.mean(), "shape () instead of (2,)"),
        (lambda values: values * 0 + 1.7e308, "Rescaled predictions"),
    ],
)
def test_wrong_output_of_a_regressor_leaves_the_others(change, message):
    model = forecast.regression(_Odd(change), lags=(1,), strategy="stacked")
    with np.errstate(divide="ignore"):
        result = _fit(model)
        tuned = _tune(model)
    assert result.weights == {"naive": 1.0}
    assert tuned.best_model == "naive"
    for failed in (result.failed_models(), tuned.failures):
        (row,) = failed.to_dict("records")
        assert (row["model"], row["stage"]) == ("mine", "predict")
        assert message in row["message"]


def test_a_forecast_that_grows_without_limit_leaves_the_others():
    model = forecast.lag_regression(
        _Odd(lambda values: values * 0 + 1e200), lags=(1,), rolling=(3,)
    )
    failed = _fit(model).failed_models()
    assert failed["stage"].item() == "predict"
    assert "Nonfinite lag feature" in failed["message"].item()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: None, "None instead of a DataFrame"),
        (lambda rows: rows.iloc[1:], "1 rows instead of 2"),
        (lambda rows: rows.assign(prediction=np.nan), "2 missing among 2"),
        (lambda rows: rows.assign(unique_id=[[], []]), "unhashable"),
    ],
)
def test_wrong_output_of_a_function_leaves_the_others(change, message):
    def model(history, future, *, freq):
        assert len(history) and freq
        return change(future[["unique_id", "ds"]].assign(prediction=1.0))

    for failed in (_fit(model).failed_models(), _tune(model).failures):
        assert failed["stage"].item() == "forecast"
        assert message in failed["message"].item()


def _divided(values):
    raise ZeroDivisionError(f"a range of zero in {values.shape[1]} days")


@pytest.mark.parametrize(
    ("function", "message"),
    [
        (_divided, "a range of zero in 5 days"),
        (lambda values: values.mean(), "for 5 values returned shape ()"),
        (lambda values: values[:, 0] * np.nan, "1 missing among 1 values"),
    ],
)
def test_a_failing_transform_leaves_the_others(function, message, tmp_path):
    model = forecast.regression(transforms={5: function})
    result = _fit(model)
    failed = result.failed_models()
    assert failed["stage"].item() == "transform"
    assert message in failed["message"].item()
    assert _tune(model).failures["stage"].item() == "transform"
    result.save(tmp_path / "skipped")
    opened = forecast.Predictor.load(tmp_path / "skipped")
    pd.testing.assert_frame_equal(opened.failed_models(), failed)


def test_an_error_of_the_metric_still_stops():
    def loss(rows):
        raise KeyError(f"no price for {len(rows)} rows")

    models = {"ridge": forecast.regression(), "naive": forecast.model("naive")}
    with pytest.raises(KeyError, match="no price"):
        forecast.Predictor(2, metric=loss).fit(
            _data(), models, windows=2, on_error="skip"
        )
