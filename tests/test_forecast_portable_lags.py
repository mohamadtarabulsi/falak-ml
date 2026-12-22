# SPDX-License-Identifier: SUL-1.0
"""Checks lag conventions and horizon selection with released covariates."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast.portable_lags import horizon_feature_plan
from falak_ml.forecast.portable_lags import lag_options


def test_template_literals_and_sparse_leads():
    """Skipped restricted columns never become common."""
    known = ["temp.1[C]", "rain_3", "temp.3[C]", "rain_avg", "tempX1[C]"]
    templates = ["temp.{h}[C]", "rain_{h}"]
    plan = horizon_feature_plan(
        known, horizon=[2, 3], horizon_feature_templates=templates
    )
    assert plan == {
        2: ("rain_avg", "tempX1[C]"),
        3: ("rain_3", "temp.3[C]", "rain_avg", "tempX1[C]"),
    }
    assert plan == horizon_feature_plan(
        known,
        horizon=2,
        output_chunk_shift=1,
        horizon_feature_templates=templates,
    )


def test_restricted_columns_can_apply_to_multiple_leads():
    assert horizon_feature_plan(
        ("rain", "sun"),
        horizon=3,
        horizon_features={1: ["rain"], 3: ["sun", "rain"]},
    ) == {1: ("rain",), 2: (), 3: ("rain", "sun")}


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"horizon_feature_templates": ["rain_{h}"], "horizon_features": {}},
        {"horizon_feature_templates": ["rain"]},
        {"horizon_feature_templates": ["rain_{h}{h}"]},
        {"horizon_feature_templates": ["rain_{h}", "typo_{h}"]},
        {"horizon_feature_templates": []},
        {"horizon_features": {3: []}},
        {"horizon_features": {False: ["rain_1"]}},
        {"horizon_features": {1: ["rain_1", "rain_1"]}},
        {"horizon_features": {2: ["unknown"]}},
    ],
)
def test_invalid_horizon_settings(options):
    with pytest.raises(ValueError):
        horizon_feature_plan(["rain_1"], horizon=2, **options)


@pytest.mark.parametrize(
    "known,templates",
    [
        ([], ["rain_{h}"]),
        (["rain_1", "rain_1"], ["rain_{h}"]),
        (["rain_0"], ["rain_{h}"]),
        (["rain_01"], ["rain_{h}"]),
        (["rain_3"], ["rain_{h}"]),
        (["rain_1_2"], ["rain_{h}_2", "rain_1_{h}"]),
    ],
)
def test_invalid_template_matches(known, templates):
    with pytest.raises(ValueError):
        horizon_feature_plan(
            known, horizon=2, horizon_feature_templates=templates
        )


def test_invalid_containers():
    with pytest.raises(TypeError):
        horizon_feature_plan(["rain_1"], horizon=2, horizon_features=[])
    with pytest.raises(TypeError):
        horizon_feature_plan(["rain_1"], horizon=2, horizon_features={1: "x"})


def test_forecasts_match_reference_and_unused_values_are_ignored():
    """Compares with MLForecast 1.1.0, max_horizon=2, static_features=[]."""
    rng = np.random.default_rng(767)
    dates = pd.date_range("2022-01-01", periods=84)
    known = ["price", "rain_1", "rain_2"]
    values = {name: rng.normal(size=84) for name in ["y", *known]}
    data = pd.DataFrame(dict(ds=dates, unique_id="first", **values))
    data["known_at"] = dates.shift(-3)
    plan = horizon_feature_plan(
        known, horizon=2, horizon_feature_templates=["rain_{h}"]
    )
    recipe = forecast.regression(
        linear_model.LinearRegression(),
        lags=[1, 7],
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        strategy="direct",
    )
    fit = forecast.fit_regression(
        data.iloc[:80], recipe, horizon=2, known=known, known_by_horizon=plan
    )
    future = data.iloc[80:82].drop(columns="y")
    predictions = fit.predict(future=future)
    np.testing.assert_allclose(
        predictions.prediction,
        [-0.5173712775193506, -0.17542178948531553],
        atol=1e-11,
        rtol=0,
    )
    future.loc[80, "rain_2"] = np.nan
    future.loc[81, "rain_1"] = 1e10
    pd.testing.assert_frame_equal(predictions, fit.predict(future=future))
    future.loc[81, "known_at"] = fit.origin
    with pytest.raises(ValueError, match="strictly"):
        fit.predict(future=future)


def test_component_overrides_and_spans():
    assert lag_options(
        {"y": [-1, -7]},
        past=("load", "supply"),
        future=("weather", "promotion"),
        lags_past_covariates={"load": 2, "default_lags": [-5]},
        lags_future_covariates={"weather": (1, 2), "default_lags": [-3, 0]},
    ) == {
        "lags": (7, 1),
        "past_lags": {"load": (-2, -1), "supply": (-5,)},
        "future_lags": {"weather": (-1, 0, 1), "promotion": (-3, 0)},
    }
    assert lag_options(3) == {"lags": (3, 2, 1)}
    assert lag_options(1, future=["a", "b"], lags_future_covariates=(0, 2))[
        "future_lags"
    ] == {"a": (0, 1), "b": (0, 1)}


@pytest.mark.parametrize(
    "spec",
    [[], [0], [-1, -1], [False], [1], [-2.0], 0, {"unknown": 2}],
)
def test_invalid_target_lags(spec):
    with pytest.raises(ValueError):
        lag_options(spec)


@pytest.mark.parametrize(
    "spec", [2, (), (0, 0), (1, -1), (1, 1.5), {"b": (0, 1)}, {}]
)
def test_invalid_future_lags(spec):
    with pytest.raises(ValueError):
        lag_options(1, future=["a"], lags_future_covariates=spec)


@pytest.mark.parametrize(
    "options",
    [
        {"past": ["stock"]},
        {"future": ["event"], "past": ["event"]},
        {"past": ["default_lags"]},
        {"lags_past_covariates": [-1]},
    ],
)
def test_invalid_lag_options(options):
    with pytest.raises(ValueError):
        lag_options(1, **options)
