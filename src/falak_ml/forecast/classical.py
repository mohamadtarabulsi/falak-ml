# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Prophet.predict_raw (Copyright 2019 Unit8 SA).
# Changes: report components for each series, check dates and finite values
# and restore the supplied row order.
"""Fits the original Prophet, BATS and TBATS estimators per series."""

from collections import abc
import copy
import importlib
import numbers
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _prophet_draws
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _sample_panel
from falak_ml.forecast._types import ExplainedForecaster, Forecaster
from falak_ml.forecast import _validation


def _provider(name: str):
    """Import an estimator only when a forecast actually needs it."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise ImportError(
            f"Install falak-ml[{name}] to use this model."
        ) from error


def _results(panel, predictions):
    """Check all providers before restoring the caller's row order."""
    values = np.asarray(predictions, dtype=float)
    if values.shape != (len(panel.targets), panel.horizon) or (
        not np.isfinite(values).all()
    ):
        raise ValueError("Expected one finite prediction per series and date.")
    panel.keys["prediction"] = values.ravel()
    return panel.keys.sort_index()


_RESERVED = {"ds", "unique_id", "y", "cap", "floor", "available_at", "known_at"}


def _feature_name(name):
    return isinstance(name, str) and name.strip() and name not in _RESERVED


def _check_term(name, settings):
    """Checks the name and options of one regressor."""
    if (
        not _feature_name(name)
        or not isinstance(settings, abc.Mapping)
        or not set(settings) <= {"standardize", "prior_scale", "mode"}
    ):
        raise ValueError(f"Invalid Prophet regressor settings for {name!r}.")
    standardize = settings.get("standardize", "auto")
    if not isinstance(standardize, bool) and standardize != "auto":
        raise ValueError("standardize must be a boolean or 'auto'.")
    if settings.get("mode") not in (None, "additive", "multiplicative"):
        raise ValueError("Unknown regressor mode.")
    scale = settings.get("prior_scale")
    if scale is not None and (
        not isinstance(scale, numbers.Real)
        or isinstance(scale, bool)
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Expected a finite, positive prior_scale.")


def _terms(regressors, seasons):
    """Check names and options before passing user settings to the provider."""
    if regressors is None:
        regressors = {}
    if not isinstance(regressors, abc.Mapping):
        raise ValueError("Expected a mapping of Prophet regressor settings.")
    terms = {}
    for name, settings in regressors.items():
        _check_term(name, settings)
        terms[name] = dict(settings)
    for season in seasons:
        condition = season.get("condition_name")
        if condition is not None and (
            not _feature_name(condition) or condition in terms
        ):
            raise ValueError("Expected a distinct condition_name column.")
    return terms


def _prophet_fit(frame, target, options, seasons, country, seed, terms, report):
    """Fit one fresh model, retaining known regressors on both date ranges."""
    if report:
        options = dict(options, uncertainty_samples=0)
    model = _provider("prophet").Prophet(**copy.deepcopy(options))
    if country is not None:
        model.add_country_holidays(country_name=country)
    conditions = set()
    for season in seasons:
        model.add_seasonality(**season)
        conditions.add(season.get("condition_name"))
    for name in frame:
        if name not in _RESERVED and name not in conditions:
            model.add_regressor(name, **terms.get(name, {}))
    train = frame.iloc[: len(target)].copy()
    train["y"] = target
    model.fit(train, seed=seed)
    future = frame.iloc[len(target) :]
    if options["uncertainty_samples"]:
        return model, future
    raw = model.predict(future, vectorized=True)
    return raw if report else raw["yhat"].to_numpy()


def _component_frame(panel, predictions):
    """Validate the date grid and contributions before attaching series IDs."""
    required = {"ds", "yhat", "trend", "additive_terms", "multiplicative_terms"}
    for frame in predictions:
        if (
            not frame.columns.is_unique
            or "unique_id" in frame
            or not required.issubset(frame)
            or len(frame) != panel.horizon
        ):
            raise ValueError("Expected one Prophet component row per date.")
    report = pd.concat(predictions, ignore_index=True)
    if not np.array_equal(report["ds"], panel.keys["ds"]):
        raise ValueError("Prophet components do not match the forecast dates.")
    if not np.isfinite(report.drop(columns="ds").to_numpy(dtype=float)).all():
        raise ValueError("Expected finite Prophet components.")
    report.insert(0, "unique_id", panel.keys["unique_id"].array)
    report.index = panel.keys.index
    return report.sort_index()


def prophet(
    *,
    country: str | None = None,
    seasonalities: abc.Sequence[abc.Mapping[str, Any]] = (),
    regressors: abc.Mapping[str, abc.Mapping[str, Any]] | None = None,
    seed: int = 1,
    **options: Any,
) -> ExplainedForecaster:
    """Build a point forecaster using the Prophet package.

    Args:
        country: Optional code for the national holiday calendar.
        seasonalities: Keyword dictionaries for add_seasonality. Optional
            condition_name selects a known binary column as a seasonal gate.
        regressors: Settings per known regressor. Supports standardize,
            prior_scale and mode. Unspecified regressors use provider defaults.
        seed: Positive fit seed, shared across series and origins.
        **options: Prophet constructor arguments, including holidays and
            changepoints. Fit uses optimization and skips interval simulation.

    Returns:
        A forecaster for released targets and known numeric regressors.
        Logistic growth requires a cap column. A floor is optional.
        Provide timezone-naive dates in the time zone of the calendar.
        Call components(history, future, freq=...) on the forecaster to
        return yhat, trend and all contributions for each series and date.
    """
    return _prophet_pipeline(
        country, seasonalities, regressors, seed, options, None
    )


def prophet_samples(
    *,
    num_samples: int = 1000,
    quantiles: abc.Sequence[float] | None = None,
    country: str | None = None,
    seasonalities: abc.Sequence[abc.Mapping[str, Any]] = (),
    regressors: abc.Mapping[str, abc.Mapping[str, Any]] | None = None,
    seed: int = 1,
    **options: Any,
) -> ExplainedForecaster:
    """Simulate Prophet paths with trend and observation uncertainty.

    Args:
        num_samples: Independent paths per series.
        quantiles: Marginal probabilities or None for paths.
        country: National holiday calendar code.
        seasonalities: Seasonal terms, optionally gated as in prophet.
        regressors: Per-regressor settings as in prophet.
        seed: Positive 32-bit fit and simulation seed.
        **options: Prophet constructor options. Fit uses optimization.
            Use num_samples to set the size of the simulation.

    Returns:
        A path or quantile forecaster for probabilistic and backtests.
        One child interpreter per panel isolates Prophet's global RNG.
        Call components(history, future, freq=...) on the forecaster for
        deterministic contributions without simulating paths.
    """
    sampling = _sample_panel.Sampling.create(num_samples, quantiles, seed)
    if sampling.seed > np.iinfo(np.uint32).max:
        raise ValueError("Expected a positive 32-bit seed.")
    return _prophet_pipeline(
        country, seasonalities, regressors, seed, options, sampling
    )


def _seasons(seasonalities):
    """Copies the user's seasons after checking their required fields."""
    if (
        not isinstance(seasonalities, abc.Sequence)
        or isinstance(seasonalities, str)
        or any(
            not isinstance(item, abc.Mapping)
            or not {"name", "period", "fourier_order"}.issubset(item)
            for item in seasonalities
        )
    ):
        raise ValueError("Expected named seasonalities.")
    return copy.deepcopy(tuple(seasonalities))


def _provider_settings(options, sampling):
    """Copies the Prophet options and allows no hidden sampling."""
    settings = copy.deepcopy(options)
    for name in ("uncertainty_samples", "mcmc_samples"):
        if settings.get(name, 0) != 0:
            raise ValueError(f"Pass {name}=0 or omit the argument.")
        settings[name] = 0
    if sampling is not None:
        settings["uncertainty_samples"] = sampling.count
    return settings


def _known_columns(history, future, freq):
    """Builds the panel and names its known columns."""
    panel = features.make_panel(history, future, freq, calendar=False)
    if history["ds"].dt.tz is not None:
        raise ValueError("Prophet requires timezone-naive dates.")
    if panel.targets.shape[1] < 2:
        raise ValueError("Prophet needs at least two observations.")
    columns = [name for name in future if name not in ("unique_id", "ds")]
    if any(not isinstance(name, str) for name in columns):
        raise ValueError("Prophet requires string regressor names.")
    return panel, columns


def _conditions(panel, columns, seasons, terms):
    """Finds the columns that switch seasons on and checks their values."""
    conditions = {
        season["condition_name"]
        for season in seasons
        if season.get("condition_name") is not None
    }
    if missing := (conditions | terms.keys()).difference(columns):
        raise ValueError(f"Missing known Prophet columns {sorted(missing)}.")
    for name in conditions:
        if not np.isin(panel.known[:, :, columns.index(name)], (0, 1)).all():
            raise ValueError(f"Expected binary condition column {name!r}.")
    return conditions


def _check_growth(settings, columns):
    logistic = settings.get("growth") == "logistic"
    if logistic != ("cap" in columns) or ("floor" in columns and not logistic):
        raise ValueError("Use cap and optional floor for logistic growth.")


def _prophet_pipeline(
    country, seasonalities, regressors, seed, options, sampling
):
    """Validate shared options and prepare identical point and sample fits."""
    seed = _validation.positive(seed, "seed")
    if country is not None and (
        not isinstance(country, str) or not country.strip()
    ):
        raise ValueError("country must be a nonempty holiday country code.")
    seasons = _seasons(seasonalities)
    terms = _terms(regressors, seasons)
    settings = _provider_settings(options, sampling)

    def forecast(history, future, *, freq, _report=False):
        """Fit on released observations and predict the full future grid."""
        panel, columns = _known_columns(history, future, freq)
        conditions = _conditions(panel, columns, seasons, terms)
        _check_growth(settings, columns)
        dates = pd.date_range(
            history["ds"].min(),
            periods=panel.known.shape[1],
            freq=_frequencies.rule(freq),
        )
        predictions = []
        for target, known in zip(panel.targets, panel.known, strict=True):
            frame = pd.DataFrame(known.copy(), columns=columns)
            for name in conditions:
                frame[name] = frame[name].astype(bool)
            frame.insert(0, "ds", dates)
            predictions.append(
                _prophet_fit(
                    frame,
                    target,
                    settings,
                    seasons,
                    country,
                    seed,
                    terms,
                    _report,
                )
            )
        if _report:
            return _component_frame(panel, predictions)
        if sampling is not None:
            draws = _prophet_draws.draw(predictions, seed)
            return sampling.format(panel, draws)
        return _results(panel, predictions)

    def components(history, future, *, freq):
        """Return deterministic Prophet components in the input row order."""
        return forecast(history, future, freq=freq, _report=True)

    forecast.components = components
    return forecast


def _periods(periods, family):
    """Prevent the estimator from silently dropping invalid seasonalities."""
    if (
        not isinstance(periods, (abc.Sequence, np.ndarray))
        or isinstance(periods, str)
        or (isinstance(periods, np.ndarray) and periods.ndim != 1)
    ):
        raise ValueError("periods must be a sequence of cycle lengths.")
    if any(
        isinstance(value, (bool, np.timedelta64))
        or not isinstance(value, numbers.Real)
        or not np.isfinite(value)
        or value < 2
        or (family == "BATS" and int(value) != value)
        for value in periods
    ):
        raise ValueError("Use finite periods >= 2 and whole numbers for BATS.")
    cycles = tuple(map(int if family == "BATS" else float, periods))
    if len(set(cycles)) != len(cycles):
        raise ValueError("Seasonal periods must be distinct.")
    return cycles


def _smoothing(family, periods, options):
    """Create one estimator per history to isolate all candidate searches."""
    cycles = _periods(periods, family)
    if "seasonal_periods" in options or "context" in options:
        raise ValueError("Use periods and the standard estimator context.")
    settings = copy.deepcopy(options)
    settings["n_jobs"] = _validation.positive(
        settings.get("n_jobs", 1), "n_jobs"
    )
    settings["seasonal_periods"] = cycles or None

    def forecast(history, future, *, freq):
        """Reject extra features since neither estimator accepts regressors."""
        panel = features.make_panel(history, future, freq, calendar=False)
        if panel.known.shape[2]:
            raise ValueError(f"{family} does not support known regressors.")
        if panel.targets.shape[1] < 2:
            raise ValueError(f"{family} needs at least two observations.")
        estimator = getattr(_provider("tbats"), family)
        predictions = []
        for target in panel.targets:
            model = estimator(**settings).fit(target.copy())
            predictions.append(model.forecast(steps=panel.horizon))
        return _results(panel, predictions)

    return forecast


def tbats(periods: abc.Sequence[float] = (), **options: Any) -> Forecaster:
    """Build a trigonometric seasonal forecaster from the tbats package.

    Args:
        periods: Seasonal cycle lengths in observations, possibly fractional.
        **options: TBATS constructor options. The default uses one worker.

    Returns:
        A per-series point forecaster with optional ARMA errors and Box-Cox.
    """
    return _smoothing("TBATS", periods, options)


def bats(periods: abc.Sequence[int] = (), **options: Any) -> Forecaster:
    """Build a seasonal state space forecaster from the tbats package.

    Args:
        periods: Integer seasonal cycle lengths in observations.
        **options: BATS constructor options. The default uses one worker.

    Returns:
        A per-series point forecaster with optional ARMA errors and Box-Cox.
    """
    return _smoothing("BATS", periods, options)
