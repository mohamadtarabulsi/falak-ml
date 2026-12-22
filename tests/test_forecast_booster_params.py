# SPDX-License-Identifier: SUL-1.0
"""Compares boosters that get extra engine parameters with the engines."""

import importlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _boosting_engines as engines
from falak_ml.forecast import polars_boosting

_ROUNDS = 12
_PARAMS = {
    "lightgbm": {
        "num_leaves": 9,
        "min_data_in_leaf": 7,
        "max_depth": -1,
        "learning_rate": 0.2,
        "lambda_l2": 3.0,
        "feature_fraction": 0.5,
    },
    "xgboost": {
        "max_leaves": 6,
        "grow_policy": "lossguide",
        "learning_rate": 0.2,
        "reg_lambda": 4.0,
    },
    "catboost": {"depth": 3, "learning_rate": 0.2, "l2_leaf_reg": 9.0},
}


def _data():
    rng = np.random.default_rng(5)
    days = pd.date_range("2025-01-01", periods=90)
    wave = 4 * np.sin(np.arange(90) / 4)
    return pd.concat(
        [
            pd.DataFrame(
                {"unique_id": name, "ds": days, "y": wave + rng.normal(size=90)}
            )
            for name in "abc"
        ],
        ignore_index=True,
    )


def _table(data):
    """Builds lags 1 and 2 of every series with loops."""
    rows, target, dates = [], [], []
    for _, part in data.groupby("unique_id"):
        values = part.y.tolist()
        for step in range(2, len(values)):
            rows.append([values[step - 1], values[step - 2]])
            target.append(values[step])
            dates.append(part.ds.iloc[step])
    query = [
        part.y.iloc[[-1, -2]].tolist() for _, part in data.groupby("unique_id")
    ]
    return np.array(rows), np.array(target), pd.Series(dates), np.array(query)


def _recipe():
    return forecast.regression(
        strategy="direct",
        lags=(1, 2),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


def _native(engine, features, target, rounds, query):
    """Trains the engine itself for a set number of rounds."""
    library = importlib.import_module(engine)
    params = _PARAMS[engine]
    if engine == "lightgbm":
        fixed = {"objective": "l2", "seed": 0, "num_threads": 1, "verbose": -1}
        matrix = library.Dataset(features, target)
        booster = library.train(params | fixed, matrix, rounds)
        return booster.predict(query)
    if engine == "xgboost":
        model = library.XGBRegressor(
            n_estimators=rounds,
            max_depth=6,
            random_state=0,
            n_jobs=1,
            tree_method="hist",
            **params,
        )
    else:
        model = library.CatBoostRegressor(
            iterations=rounds,
            random_seed=0,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
            **params,
        )
    return model.fit(features, target).predict(query)


@pytest.mark.parametrize("engine", _PARAMS)
def test_holdout_fit_matches_the_engine_with_the_same_params(engine):
    pytest.importorskip(engine)
    data = _data()
    result = forecast.fit_boosted_regression(
        data,
        engine,
        validation_size=20,
        model=_recipe(),
        rounds=_ROUNDS,
        params=_PARAMS[engine],
    )
    features, target, dates, query = _table(data)
    early = (dates < data.ds.max() - pd.Timedelta(19, "D")).to_numpy()
    chosen = result.validation.best_iteration.item()
    expected = _native(engine, features[early], target[early], chosen, query)
    np.testing.assert_allclose(result.predict().prediction, expected, rtol=1e-5)


@pytest.mark.parametrize("engine", _PARAMS)
def test_round_search_refits_the_engine_with_the_same_params(engine, tmp_path):
    pytest.importorskip(engine)
    data = _data()
    result = forecast.fit_boosted_cv(
        data,
        engine,
        windows=2,
        model=_recipe(),
        rounds=_ROUNDS,
        params=_PARAMS[engine],
    )
    features, target, _, query = _table(data)
    expected = _native(engine, features, target, result.best_iteration, query)
    points = result.fitted.predict()
    np.testing.assert_allclose(points.prediction, expected, rtol=1e-5)
    forecast.save_regression(result.fitted, tmp_path / "model")
    opened = forecast.load_regression(tmp_path / "model", trusted=True)
    pd.testing.assert_frame_equal(opened.predict(), points)


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost"])
def test_polars_search_keeps_the_params_in_the_saved_model(engine, tmp_path):
    pytest.importorskip(engine)
    polars = pytest.importorskip("polars")
    data = _data()
    result = forecast.fit_polars_boosted_cv(
        polars.from_pandas(data),
        engine,
        windows=2,
        rounds=_ROUNDS,
        lags=[1, 2],
        params=_PARAMS[engine],
    )
    features, target, _, query = _table(data)
    expected = _native(engine, features, target, result.best_iteration, query)
    points = result.predict().sort("unique_id")
    np.testing.assert_allclose(points["prediction"], expected, rtol=1e-5)
    result.fitted.save(tmp_path / "model")
    opened = forecast.PolarsFitted.load(tmp_path / "model", trusted=True)
    assert opened.predict().sort("unique_id").equals(points)
    (estimators,) = opened.estimators.values()
    assert next(iter(estimators.values())).options.params == _PARAMS[engine]


@pytest.mark.parametrize(
    "engine, others, names",
    [
        (
            "lightgbm",
            {"max_leaf": 5, "min_child_samples": 9, "eta": 0.3, "verbose": -1},
            {"num_leaves": 5, "min_data_in_leaf": 9, "learning_rate": 0.3},
        ),
        ("xgboost", {"eta": 0.3}, {"learning_rate": 0.3}),
        (
            "catboost",
            {"max_depth": 2, "eta": 0.3},
            {"depth": 2, "learning_rate": 0.3},
        ),
    ],
)
def test_other_names_of_a_parameter_replace_the_default(engine, others, names):
    pytest.importorskip(engine)
    forecasts = [
        forecast.fit_boosted_cv(
            _data(), engine, windows=1, model=_recipe(), rounds=5, params=params
        )
        .predict()
        .prediction
        for params in (others, names, None)
    ]
    np.testing.assert_array_equal(forecasts[0], forecasts[1])
    assert np.abs(forecasts[0] - forecasts[2]).max() > 0.01


def test_dropout_uses_all_rounds_because_it_never_stops_early():
    lightgbm = pytest.importorskip("lightgbm")
    data = _data()
    params = {"boosting": "dart", "drop_rate": 0.5}
    with pytest.warns(UserWarning, match="not available in dart mode"):
        result = forecast.fit_boosted_regression(
            data,
            validation_size=20,
            model=_recipe(),
            rounds=_ROUNDS,
            params=params,
        )
    assert result.validation.best_iteration.item() == _ROUNDS
    features, target, dates, query = _table(data)
    early = (dates < data.ds.max() - pd.Timedelta(19, "D")).to_numpy()
    settings = {
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 2,
        "learning_rate": 0.05,
        "num_threads": 1,
        "verbose": -1,
        "seed": 0,
    }
    booster = lightgbm.train(
        settings | params,
        lightgbm.Dataset(features[early], target[early]),
        _ROUNDS,
    )
    np.testing.assert_allclose(
        result.predict().prediction, booster.predict(query)
    )


@pytest.mark.parametrize(
    "engine, params, error, message",
    [
        (
            "lightgbm",
            {"n_estimators": 9},
            ValueError,
            "Use the argument rounds",
        ),
        ("catboost", {"iterations": 9}, ValueError, "Use the argument rounds"),
        ("catboost", {"od_wait": 3}, ValueError, "Use the argument patience"),
        ("xgboost", {"random_state": 1}, ValueError, "Use the argument seed"),
        ("xgboost", {"objective": "x"}, ValueError, "'objective'. Falak ML"),
        ("xgboost", {"missing": 0.0}, ValueError, "'missing'. Falak ML"),
        ("catboost", {"thread_count": 2}, ValueError, "'thread_count'. Falak"),
        ("xgboost", {"device": "cuda"}, ValueError, "arguments device and"),
        ("catboost", {"task_type": "GPU"}, ValueError, "arguments device and"),
        ("lightgbm", {"num_leaf": 3, "max_leaf": 4}, ValueError, "two names"),
        ("lightgbm", {1: 2}, TypeError, "params must map names"),
        ("lightgbm", [("num_leaves", 3)], TypeError, "params must map names"),
    ],
)
def test_refused_params(engine, params, error, message):
    for fit in (
        lambda **k: forecast.fit_boosted_regression(validation_size=9, **k),
        lambda **k: forecast.fit_boosted_cv(windows=1, **k),
    ):
        with pytest.raises(error, match=message):
            fit(data=_data(), engine=engine, params=params)


def test_lightgbm_names_are_complete():
    lightgbm = pytest.importorskip("lightgbm")
    # pylint: disable-next=protected-access
    names = lightgbm.basic._ConfigAliases._get_all_param_aliases()
    for key in (
        "num_iterations early_stopping_round seed num_threads objective "
        "metric categorical_feature device_type num_gpu"
    ).split():
        for name in {key, *names[key]}:
            with pytest.raises(ValueError, match=f"'{name}'"):
                engines.Settings("lightgbm", 1, 1, 6, 0.1, 0, params={name: 1})
    for key in "num_leaves min_data_in_leaf learning_rate verbosity".split():
        for name in {key, *names[key]}:
            options = engines.Settings(
                "lightgbm", 1, 1, 6, 0.1, 0, params={name: 1}
            )
            assert options.params == {key: 1}


def test_a_misspelled_lightgbm_name_is_refused():
    pytest.importorskip("lightgbm")
    for fit in (
        lambda **k: forecast.fit_boosted_regression(validation_size=9, **k),
        lambda **k: forecast.fit_boosted_cv(windows=1, **k),
    ):
        with pytest.raises(ValueError, match="no parameter 'num_leafs'"):
            fit(data=_data(), params={"num_leafs": 9, "num_leaves": 9})


def test_a_lightgbm_without_its_list_of_names_still_trains(monkeypatch):
    lightgbm = pytest.importorskip("lightgbm")

    def fit():
        result = forecast.fit_boosted_cv(
            _data(), windows=1, rounds=3, params={"num_leaves": 3}
        )
        return result.predict().prediction

    expected = fit()
    # pylint: disable-next=protected-access
    monkeypatch.delattr(lightgbm.basic._ConfigAliases, "_get_all_param_aliases")
    np.testing.assert_array_equal(fit(), expected)


def test_histograms_by_row_replace_the_default_by_column():
    pytest.importorskip("lightgbm")
    points = [
        forecast.fit_boosted_cv(
            _data(), windows=1, model=_recipe(), rounds=5, params=params
        )
        .predict()
        .prediction
        for params in ({"force_row_wise": True}, None)
    ]
    np.testing.assert_allclose(*points, rtol=1e-6)


def test_a_learner_saved_without_params_can_train_again():
    pytest.importorskip("lightgbm")
    # pylint: disable=protected-access
    features, target, _, query = _table(_data())
    older = engines.Settings("lightgbm", 5, 1, 6, 0.1, 0)
    current = polars_boosting._Stage(older, 5).fit(features, target)
    del older.__dict__["params"]
    stage = polars_boosting._Stage(older, 5).fit(features, target)
    np.testing.assert_array_equal(stage.predict(query), current.predict(query))
