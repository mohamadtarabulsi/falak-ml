# SPDX-License-Identifier: SUL-1.0
"""Exercise the forecasting adapters with real Darts and MLForecast models."""

import importlib

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from benchmarks import reference_models as engines
from falak_ml.forecast import runner


def _data(freq: str = "D") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return two distinct series with known schedules and shuffled rows."""
    dates = pd.date_range("2024-01-01", periods=40, freq=freq)
    schedule = np.random.default_rng(11).normal(size=80)
    rows = pd.DataFrame(
        {
            "unique_id": np.repeat(["west", "east"], 40),
            "ds": dates.append(dates),
            "y": 31.0 + 5.0 * schedule,
            "schedule": schedule,
        }
    )
    history = rows[rows["ds"] < dates[-5]]
    future = rows[rows["ds"] >= dates[-5]].drop(columns=["y"])
    return history.sample(frac=1, random_state=5), future.iloc[::-1]


def _check_schedule(
    predictions: pd.DataFrame, future: pd.DataFrame, tolerance: float
) -> None:
    """Verify both key alignment and the known target relationship."""
    keys = ["unique_id", "ds"]
    pd.testing.assert_frame_equal(predictions[keys], future[keys])
    np.testing.assert_allclose(
        predictions["prediction"],
        31.0 + 5.0 * future["schedule"],
        atol=tolerance,
    )


@pytest.mark.parametrize("global_model", [False, True])
@pytest.mark.parametrize("freq", ["D", "h", "MS", "W-SUN"])
def test_darts_schedule(global_model: bool, freq: str) -> None:
    """Recover a known relationship for each panel key and frequency.

    Args:
        global_model: Whether to train across series.
        freq: Calendar offset passed to the model.
    """
    pytest.importorskip("darts")
    history, future = _data(freq)
    model = engines.darts_model(global_model=global_model, covariates=True)
    _check_schedule(model(history, future, freq=freq), future, 1e-8)


@pytest.mark.parametrize("freq", ["D", "h", "MS", "W-SUN"])
def test_mlforecast_schedule(freq: str) -> None:
    """Predict a known future signal, with tolerance for Ridge shrinkage.

    Args:
        freq: Calendar offset passed to the model.
    """
    pytest.importorskip("mlforecast")
    history, future = _data(freq)
    model = engines.mlforecast_model(covariates=True)
    _check_schedule(model(history, future, freq=freq), future, 0.5)


def test_darts_seasonal_local() -> None:
    """Reproduce each series' last week with a fresh model for every fit."""
    models = pytest.importorskip("darts.models")
    history, future = _data()
    fitted = []

    def factory():
        fitted.append(models.NaiveSeasonal(K=7))
        return fitted[-1]

    model = engines.darts_model(factory)
    predicted = model(history, future, freq="D")
    changed = model(history, future.assign(schedule=999.0), freq="D")
    pd.testing.assert_frame_equal(predicted, changed)
    assert len(fitted) == 4
    previous = history.assign(ds=history["ds"] + pd.offsets.Day(7))
    expected = future.merge(previous, on=["unique_id", "ds"], how="left")
    np.testing.assert_allclose(predicted["prediction"], expected["y"])


def test_darts_global_fits_history_only() -> None:
    """Keep known future covariates out of global model fitting."""
    models = pytest.importorskip("darts.models")
    history, future = _data()
    fitted = []

    def factory():
        model = models.LinearRegressionModel(lags_future_covariates=[0])
        fitted.append(model)
        return model

    model = engines.darts_model(factory, global_model=True, covariates=True)
    _check_schedule(model(history, future, freq="D"), future, 1e-8)
    assert len(fitted) == 1
    single = model(
        history[history["unique_id"] == "east"],
        future[future["unique_id"] == "east"],
        freq="D",
    )
    _check_schedule(single, future[future["unique_id"] == "east"], 1e-8)
    assert len(fitted) == 2
    assert fitted[-1].future_covariate_series.end_time() == history["ds"].max()


def test_mlforecast_select_estimator() -> None:
    """Select a named estimator from an actual multi-model MLForecast fit."""
    library = pytest.importorskip("mlforecast")
    history, future = _data()

    def factory():
        return library.MLForecast(
            models={
                "linear": linear_model.LinearRegression(),
                "ridge": linear_model.Ridge(),
            },
            freq="D",
            lags=[1, 7],
        )

    model = engines.mlforecast_model(factory, model="linear", covariates=True)
    _check_schedule(model(history, future, freq="D"), future, 1e-8)
    for name in (None, "missing"):
        ambiguous = engines.mlforecast_model(factory, model=name)
        with pytest.raises(ValueError, match="linear.*ridge"):
            ambiguous(history, future, freq="D")


def test_mlforecast_default_ignores_covariates() -> None:
    """Match a manual pooled, recursive Ridge fit and forecast."""
    library = pytest.importorskip("mlforecast")
    history, future = _data()
    keys = ["unique_id", "ds"]
    reference = library.MLForecast(
        models={"expected": linear_model.Ridge()}, freq="D", lags=[1, 2, 7, 14]
    )
    reference.fit(history[keys + ["y"]].sort_values(keys), static_features=[])
    expected = future.merge(reference.predict(5), on=keys, how="left")
    result = engines.mlforecast_model()(history, future, freq="D")
    np.testing.assert_allclose(result["prediction"], expected["expected"])


@pytest.mark.parametrize(
    "builder", [engines.darts_model, engines.mlforecast_model]
)
def test_bad_arguments(builder) -> None:
    """Reject non-factories and accidental target disclosure.

    Args:
        builder: Adapter to configure.
    """
    with pytest.raises(TypeError, match="factory"):
        builder(object())
    with pytest.raises(TypeError, match="booleans"):
        builder(covariates="false")
    pytest.importorskip(
        "darts" if builder is engines.darts_model else "mlforecast"
    )
    history, future = _data()
    short = history[history["ds"] >= history["ds"].max() - pd.offsets.Day(13)]
    with pytest.raises(ValueError, match="15 published steps"):
        builder()(short, future, freq="D")
    with pytest.raises(ValueError, match="target y"):
        builder()(history, future.assign(y=1), freq="D")
    with pytest.raises(ValueError, match="covariates"):
        builder(covariates=True)(
            history, future.drop(columns="schedule"), freq="D"
        )


def test_invalid_column() -> None:
    """Prevent panel keys from being selected as the forecast."""
    with pytest.raises(ValueError, match="panel key"):
        engines.mlforecast_model(model="ds")


@pytest.mark.parametrize("case", ["dates", "duplicate", "nonfinite"])
def test_malformed_prediction(case: str) -> None:
    """Fail if an estimator returns wrong dates, duplicates or invalid values.

    Args:
        case: Fault inserted into the output of an MLForecast predictor.
    """
    library = pytest.importorskip("mlforecast")
    history, future = _data()

    class BrokenForecast(library.MLForecast):
        """Produce invalid predictions on demand."""

        def predict(self, *args, **kwargs):
            results = super().predict(*args, **kwargs)
            if case == "dates":
                results["ds"] += pd.offsets.Day(1)
            elif case == "duplicate":
                results.iloc[1] = results.iloc[0]
            else:
                results["ridge"] = np.inf
            return results

    def factory():
        return BrokenForecast(
            models={"ridge": linear_model.Ridge()}, freq="D", lags=[1]
        )

    error = {
        "dates": "unexpected series",
        "duplicate": "one forecast",
        "nonfinite": "finite",
    }[case]
    with pytest.raises(ValueError, match=error):
        engines.mlforecast_model(factory)(history, future, freq="D")


def test_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explain missing extras while preserving transitive import failures.

    Args:
        monkeypatch: Fixture for simulating missing packages.
    """
    history, future = _data()

    def missing(name):
        dependency = "internal" if name == "darts" else name
        raise ModuleNotFoundError(name=dependency)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(ImportError, match=r"mlforecast.*--group benchmarks"):
        engines.mlforecast_model()(history, future, freq="D")
    with pytest.raises(ModuleNotFoundError) as error:
        engines.darts_model()(history, future, freq="D")
    assert error.value.name == "internal"


# The target of this made-up data is a line through its schedule.
@pytest.mark.filterwarnings("ignore:'schedule' almost repeats the target")
def test_both_engines_forecast_across_delayed_publication() -> None:
    """Check forecasts are invariant to unreleased labels in a full run."""
    pytest.importorskip("darts")
    pytest.importorskip("mlforecast")
    history, future = _data()
    sales = pd.concat([history, future], ignore_index=True)
    sales["available_at"] = sales["ds"] + pd.offsets.Day(2)
    sales["known_at"] = "2023-01-01"
    models = {
        "darts": engines.darts_model(global_model=True, covariates=True),
        "mlforecast": engines.mlforecast_model(covariates=True),
    }

    def evaluate():
        return runner.run(
            sales,
            models,
            horizon=5,
            windows=2,
            known=["schedule"],
            ensemble=False,
            select=False,
        )

    result = evaluate()
    assert set(result.leaderboard["model"]) == set(models)
    assert (result.backtest["bridge"] == 2).all()
    assert (result.future["bridge"] == 2).all()
    assert result.future["ds"].min() == future["ds"].min()
    assert len(result.future) == 2 * len(future)
    unreleased = sales["available_at"] >= future["ds"].min()
    sales.loc[unreleased, "y"] += 100000.0
    perturbed = evaluate()
    pd.testing.assert_series_equal(
        result.future["prediction"], perturbed.future["prediction"]
    )
    pd.testing.assert_series_equal(
        result.backtest["prediction"], perturbed.backtest["prediction"]
    )
