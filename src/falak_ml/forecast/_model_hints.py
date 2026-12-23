# SPDX-License-Identifier: SUL-1.0
"""Suggests Falak names for models and options of other libraries."""

from collections import abc
import difflib
import re

# Names whose spelling does not lead to the right Falak model. Every other
# name, such as AutoARIMA or NBEATSModel, is found by comparing spellings.
NAMES = {
    'forecast.model("ets", code="AAA", period=12)': (
        "ExponentialSmoothing HoltWinters"
    ),
    'forecast.model("ets", code="AAN")': "Holt",
    'forecast.model("ets", code="ANN")': (
        "SES SimpleExponentialSmoothing SimpleExponentialSmoothingOptimized"
    ),
    'forecast.model("auto_theta", model="STM", period=12)': "Theta",
    'forecast.model("auto_theta", model="OTM", period=12)': "OptimizedTheta",
    'forecast.model("auto_theta", model="DSTM", period=12)': "DynamicTheta",
    'forecast.model("auto_theta", model="DOTM", period=12)': (
        "DynamicOptimizedTheta"
    ),
    'forecast.model("seasonal", period=12)': (
        "NaiveSeasonal SeasonalNaive SNaive GlobalNaiveSeasonal"
    ),
    'forecast.model("seasonal_mean", period=12)': (
        "SeasonalAverage SeasonalWindowAverage"
    ),
    'forecast.model("mean")': "NaiveMean Average HistoricAverage",
    'forecast.model("drift")': "NaiveDrift RandomWalkWithDrift",
    'forecast.model("moving_average", window=7)': (
        "NaiveMovingAverage WindowAverage"
    ),
    'forecast.model("aggregate_baseline", window=7)': "GlobalNaiveAggregate",
    'forecast.model("rolling_drift", window=7)': "GlobalNaiveDrift",
    'forecast.model("croston")': "CrostonClassic",
    "forecast.n4sid(order=2)": "KalmanForecaster N4SID",
    'forecast.model("tft")': "TemporalFusionTransformer",
    'forecast.model("transformer")': "VanillaTransformer",
    'forecast.model("nbeats")': "NBEATSx",
    'forecast.model("tsmixer")': "TSMixerx",
    'forecast.model("chronos")': "ChronosBolt",
    'forecast.model("ar_rnn")': "RNNModel",
    'forecast.model("rnn")': "BlockRNNModel",
    'forecast.model("knn")': "KNeighbors",
    'forecast.model("forest")': "ExtraTrees",
    'forecast.model("boosting")': "GradientBoosting",
    'forecast.model("hist_boosting")': "HistGradientBoosting",
    "forecast.regression(LGBMRegressor())": (
        "LightGBM LGBM LGB RecursiveTabular"
    ),
    'forecast.regression(LGBMRegressor(), strategy="direct")': (
        "PerStepTabular"
    ),
    "forecast.masked_tabular(LGBMRegressor())": "DirectTabular",
    "forecast.regression(XGBRegressor())": "XGB XGBoost",
    "forecast.regression(make_pipeline(CatBoostRegressor()))": "CatBoost",
    "forecast.regression(LinearRegression())": "Linear LinearRegression",
    "forecast.regression(estimator)": "SKLearnModel RegressionModel MLForecast",
    "forecast.predict_proba(...)": (
        "LightGBMClassifier XGBClassifier CatBoostClassifier SKLearnClassifier"
    ),
    "forecast.run(data, models, ...)": "EnsembleModel NaiveEnsembleModel",
    "forecast.stack(run)": "RegressionEnsembleModel",
    "forecast.intervals(...)": "ConformalNaiveModel",
    "forecast.conformalized_quantiles(...)": "ConformalQRModel",
    "forecast.kalman_filter(...)": "KalmanFilter",
    "forecast.moving_average_filter(...)": "MovingAverageFilter",
    "forecast.gaussian_process_filter(...)": "GaussianProcessFilter",
    "forecast.statsforecast_model(...)": "StatsForecastModel",
    "forecast.neuralforecast_model(...)": "NeuralForecastModel",
}
# Classes that Falak runs through the library they come from.
STATSFORECAST = (
    "ARCH AutoRegressive AutoTBATS ConformalSeasonalPool GARCH LocalLevel "
    "LocalLinearTrend MSTL SeasonalExponentialSmoothing "
    "SeasonalExponentialSmoothingOptimized SmoothTrend UCM"
).split()
NEURALFORECAST = (
    "Autoformer BiTCN DeepNPTS DilatedRNN FEDformer Informer KAN RMoK SOFTS "
    "SOFTSSharp StemGNN TimeMixer TimeXer TimesNet XLinear iTransformer xLSTM"
).split()

# Option names of other libraries, then a Falak option and how to pass it.
OPTIONS = {
    "K season_length seasonal_periods": {
        "period": "period=12",
        "periods": "periods=(12,)",
        "seasonal_order": "seasonal_order=(P, D, Q, 12)",
    },
    "p d q": {
        "difference": "order=(p, q), difference=d",
        "order": "order=(p, d, q)",
    },
}


def _key(name: str) -> str:
    """Ignores case and punctuation, so N-BEATS equals nbeats."""
    return re.sub(r"[\W_]", "", name.lower())


CALLS = {
    **{_key(n): call for call, names in NAMES.items() for n in names.split()},
    **{
        _key(n): f"forecast.statsforecast_model({n}(...))"
        for n in STATSFORECAST
    },
    **{
        _key(n): f'forecast.neuralforecast_model("{n}")' for n in NEURALFORECAST
    },
}


def suggest(name: str, choices: abc.Iterable[str]) -> str | None:
    """Finds the call that replaces a name missing from the catalog.

    Args:
        name: Unknown model name, possibly a class of another library.
        choices: Every name that forecast.model() accepts.

    Returns:
        Code to try, or None if nothing comes close.
    """
    known = {_key(key): f'forecast.model("{key}")' for key in choices}
    known.update(CALLS)
    full = _key(name)
    short = re.sub("(model|regressor)$", "", full)
    for key in (full, short, short.removeprefix("auto")):
        if key in known:
            return known[key]
    close = difflib.get_close_matches(short, known, 1, 0.8)
    return known[close[0]] if close else None


def option(given: abc.Iterable[str], accepted: abc.Container[str]) -> str:
    """Finds the option that replaces one of another library.

    Args:
        given: Option names in the failed call.
        accepted: Option names of the chosen model.

    Returns:
        The option to pass, or an empty string if the model has none.
    """
    for names, options in OPTIONS.items():
        if set(names.split()).intersection(given):
            for key, text in options.items():
                if key in accepted:
                    return text
    return ""
