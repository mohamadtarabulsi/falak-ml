# SPDX-License-Identifier: SUL-1.0
"""Check that names from other libraries lead to calls that exist."""

import re

import pytest
from sklearn import linear_model
from sklearn import pipeline

from falak_ml import forecast
from falak_ml.forecast import _model_hints

_TARGETS = sorted(set(_model_hints.CALLS.values()))


@pytest.mark.parametrize(
    ("name", "call"),
    [
        # Darts
        ("NBEATSModel", 'forecast.model("nbeats")'),
        ("NHiTSModel", 'forecast.model("nhits")'),
        ("TFTModel", 'forecast.model("tft")'),
        ("RNNModel", 'forecast.model("ar_rnn")'),
        ("BlockRNNModel", 'forecast.model("rnn")'),
        ("Chronos2Model", 'forecast.model("chronos")'),
        ("TimesFM2p5Model", 'forecast.model("timesfm")'),
        ("KalmanForecaster", "forecast.n4sid(order=2)"),
        ("NaiveSeasonal", 'forecast.model("seasonal", period=12)'),
        ("LightGBMModel", "forecast.regression(LGBMRegressor())"),
        ("XGBModel", "forecast.regression(XGBRegressor())"),
        ("LinearRegressionModel", "forecast.regression(LinearRegression())"),
        ("RandomForestModel", 'forecast.model("random_forest")'),
        ("SKLearnModel", "forecast.regression(estimator)"),
        ("XGBClassifierModel", "forecast.predict_proba(...)"),
        ("RegressionEnsembleModel", "forecast.stack(run)"),
        ("StatsForecastModel", "forecast.statsforecast_model(...)"),
        # StatsForecast
        ("AutoARIMA", 'forecast.model("auto_arima")'),
        ("CrostonSBA", 'forecast.model("croston_sba")'),
        ("HistoricAverage", 'forecast.model("mean")'),
        ("Theta", 'forecast.model("auto_theta", model="STM", period=12)'),
        ("HoltWinters", 'forecast.model("ets", code="AAA", period=12)'),
        ("MSTL", "forecast.statsforecast_model(MSTL(...))"),
        # Not Falak's linear_trend, which fits one straight line.
        (
            "LocalLinearTrend",
            "forecast.statsforecast_model(LocalLinearTrend(...))",
        ),
        # MLForecast and scikit-learn
        ("LGBMRegressor", "forecast.regression(LGBMRegressor())"),
        ("AutoRidge", 'forecast.model("ridge")'),
        ("ExtraTreesRegressor", 'forecast.model("forest")'),
        ("KNeighborsRegressor", 'forecast.model("knn")'),
        # AutoGluon and NeuralForecast
        ("DirectTabular", "forecast.masked_tabular(LGBMRegressor())"),
        ("RecursiveTabular", "forecast.regression(LGBMRegressor())"),
        ("SeasonalNaive", 'forecast.model("seasonal", period=12)'),
        ("TemporalFusionTransformer", 'forecast.model("tft")'),
        ("PatchTST", 'forecast.model("patchtst")'),
        ("Toto2", 'forecast.model("toto")'),
        ("iTransformer", 'forecast.neuralforecast_model("iTransformer")'),
        ("AutoNBEATSx", 'forecast.model("nbeats")'),
        # Other spellings and typing errors
        ("n-beats", 'forecast.model("nbeats")'),
        ("Exponential Smoothing", _model_hints.CALLS["holtwinters"]),
        ("sarima", 'forecast.model("sarimax")'),
        ("arimaa", 'forecast.model("arima")'),
        ("transfomer", 'forecast.model("transformer")'),
        ("lightgmb", "forecast.regression(LGBMRegressor())"),
        ("snaive", 'forecast.model("seasonal", period=12)'),
        ("linear", "forecast.regression(LinearRegression())"),
    ],
)
def test_unknown_name_gets_one_line_with_the_right_call(name, call) -> None:
    with pytest.raises(ValueError) as caught:
        forecast.model(name)
    assert str(caught.value) == (
        f"Unknown model {name!r}. Try {call}. "
        "forecast.model_names() lists all names."
    )


@pytest.mark.parametrize("name", ["magic", "MultivariateModel", "auto", "", 3])
def test_no_guess_without_a_close_name(name) -> None:
    with pytest.raises(ValueError) as caught:
        forecast.model(name)
    assert str(caught.value) == (
        f"Unknown model {name!r}. forecast.model_names() lists all names."
    )


@pytest.mark.parametrize("call", _TARGETS)
def test_every_suggested_call_exists(call: str) -> None:
    function = re.match(r"forecast\.(\w+)\(", call)[1]
    assert callable(getattr(forecast, function))
    if function in {"model", "regression", "masked_tabular", "n4sid"}:
        ridge = linear_model.Ridge
        names = {
            "forecast": forecast,
            "make_pipeline": pipeline.make_pipeline,
            "estimator": ridge(),
            "LinearRegression": linear_model.LinearRegression,
            # Stand-ins, so that no optional package is needed.
            "LGBMRegressor": ridge,
            "XGBRegressor": ridge,
            "CatBoostRegressor": ridge,
        }
        assert callable(eval(call, names))  # pylint: disable=eval-used


def test_no_name_has_two_calls() -> None:
    names = " ".join(_model_hints.NAMES.values()).split()
    names += _model_hints.STATSFORECAST + _model_hints.NEURALFORECAST
    assert len(names) == len(_model_hints.CALLS)


def test_statsforecast_classes_exist() -> None:
    models = pytest.importorskip("statsforecast.models")
    for name in _model_hints.STATSFORECAST:
        assert callable(getattr(models, name).forecast)


def test_neuralforecast_classes_exist() -> None:
    models = pytest.importorskip("neuralforecast.models")
    for name in _model_hints.NEURALFORECAST:
        assert callable(getattr(models, name))


def test_catboost_call_runs() -> None:
    catboost = pytest.importorskip("catboost")
    call = _model_hints.suggest("CatBoostModel", forecast.model_names())
    model = eval(  # pylint: disable=eval-used
        call,
        {
            "forecast": forecast,
            "make_pipeline": pipeline.make_pipeline,
            "CatBoostRegressor": catboost.CatBoostRegressor,
        },
    )
    assert callable(model)
