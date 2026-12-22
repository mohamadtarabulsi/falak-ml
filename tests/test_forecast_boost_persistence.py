# SPDX-License-Identifier: SUL-1.0
"""Check numerical and refit fidelity of saved boosted point forecasts."""

# pylint: disable=protected-access
import json
import struct

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast
from falak_ml.forecast import _booster_archive as recipes
from falak_ml.forecast import _booster_tables as tables
from falak_ml.forecast import _predictor_models
from falak_ml.forecast import _tabular_learners as learners
from falak_ml.forecast import _tree_tables
from falak_ml.forecast import persistence_schema


@pytest.fixture(name="family", params=learners.OPTIONAL + learners.BOOSTED)
def _family(request):
    """Separately exercises optional engines when installed."""
    if request.param in learners.OPTIONAL:
        pytest.importorskip(request.param)
    return request.param


def _data():
    index = np.arange(70)
    return pd.DataFrame(
        dict(
            ds=pd.date_range("2025-01-01", periods=len(index)),
            y=np.sin(index / 3) + index / 10,
            weight=1 + index % 3,
        )
    )


def _estimator(name, trial=0):
    return learners.estimator(name, trial, 42, recipes._constructors((name,)))


def test_regression(family, tmp_path):
    """Preserves a direct model with selected leads and scaled targets."""
    recipe = forecast.regression(_estimator(family, 1), strategy="direct")
    frame = _data().drop(columns="weight")
    fit = forecast.fit_regression(frame.iloc[:-2], recipe, horizon=(1, 3))
    path = tmp_path / "point.falak"
    forecast.save_regression(fit, path)
    loaded = forecast.load_regression(path)
    pd.testing.assert_frame_equal(fit.predict(), loaded.predict(), rtol=1e-12)
    fit.update(frame.tail(2))
    loaded.update(frame.tail(2))
    pd.testing.assert_frame_equal(fit.predict(), loaded.predict(), rtol=1e-12)


def _compare(before, after):
    assert before.model_names == after.model_names
    for name in before.model_names:
        pd.testing.assert_frame_equal(
            before.predict(model=name), after.predict(model=name), rtol=1e-12
        )


def test_predictor(family, tmp_path):
    """Checks each learner and the blend before and after retraining."""
    frame = _data()
    fit = forecast.auto_tabular(
        frame.iloc[:-2],
        horizon=2,
        families=[family],
        windows=1,
        sample_weight="weight",
    )
    path = tmp_path / "forecast.falak"
    fit.save(path)
    loaded = forecast.Predictor.load(path)
    _compare(fit, loaded)
    fit.update(frame.tail(2), refit=True)
    loaded.update(frame.tail(2), refit=True)
    _compare(fit, loaded)
    loaded.refit_full().save(path)
    _compare(fit.refit_full(), forecast.Predictor.load(path))


def test_exact_thresholds(family):
    """Checks exact boundaries and their neighbors in the engine precision."""
    index = np.arange(100)
    design = np.column_stack((index / 7, np.cos(index)))
    model = _estimator(family).fit(design, np.sin(index / 3) + index / 10)
    forest = tables.convert(model, family)
    internal = forest.nodes[forest.nodes[:, 0] != -1]
    assert len(internal)
    quantized = family in ("xgboost", "catboost", "gradient_boosting")
    dtype = np.float32 if quantized else np.float64
    thresholds = np.unique(internal[:, 1].astype(dtype))
    values = np.concatenate(
        (
            np.nextafter(thresholds, dtype(-np.inf)),
            thresholds,
            np.nextafter(thresholds, dtype(np.inf)),
        )
    )
    probes = np.column_stack((values, values)).astype(float)
    np.testing.assert_allclose(
        model.predict(probes), forest.predict(probes), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("family", learners.OPTIONAL)
def test_optional_imports(family, monkeypatch, tmp_path):
    pytest.importorskip(family)
    frame = _data()
    fit = forecast.auto_tabular(frame, horizon=2, windows=1, families=[family])
    path = tmp_path / "forecast.falak"
    fit.save(path)

    def missing(_):
        raise ImportError("Engine is missing")

    monkeypatch.setattr(recipes, "_constructors", missing)
    loaded = forecast.Predictor.load(path)
    loaded.save(path)
    _compare(fit, forecast.Predictor.load(path))
    with pytest.raises(ImportError, match="Engine is missing"):
        loaded.refit_full()


def test_constant_response(family):
    design = np.ones((5, 2))
    target = np.full(5, 123.456789)
    model = _estimator(family).fit(design, target)
    forest = tables.convert(model, family)
    np.testing.assert_allclose(
        model.predict(design), forest.predict(design), rtol=1e-12
    )
    with pytest.raises(ValueError, match="Mismatched"):
        tables.convert(forest, "unknown")


def _xgb():
    return {
        "family": "xgboost",
        "weighted": True,
        "parameters": dict(
            n_jobs=1,
            tree_method="hist",
            n_estimators=80,
            learning_rate=0.1,
            max_depth=6,
            random_state=1,
        ),
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"n_jobs": True},
        {"n_estimators": 257},
        {"max_depth": 9},
        {"learning_rate": np.nan},
        {"callbacks": ["unrecognized"]},
        {"objective": "count:poisson"},
        {"tree_method": "approx"},
        {"random_state": -1},
    ],
)
def test_unsafe_parameters(changes):
    info = _xgb()
    info["parameters"].update(changes)
    with pytest.raises(ValueError, match="Unsupported"):
        recipes.restore(info)


def test_invalid_recipe():
    with pytest.raises(ValueError, match="recipe"):
        recipes.restore({"arbitrary": 1})
    with pytest.raises(ValueError, match="family"):
        recipes.restore({**_xgb(), "family": "other_module.OtherClass"})
    with pytest.raises(ValueError, match="objective"):
        recipes.describe(ensemble.HistGradientBoostingRegressor(loss="poisson"))
    with pytest.raises(ValueError, match="constructor"):
        recipes.describe(learners._WeightedBooster(dict, {}))


def test_tree_bounds():
    with pytest.raises(ValueError, match="256"):
        _tree_tables.Forest(
            np.tile([-1.0, 0, 0], (257, 1)), 0, 1, False, "lightgbm"
        )
    nodes = [[0, 0, 2 * i] for i in range(9, 0, -1)] + [[-1, 0, 0]] * 10
    with pytest.raises(ValueError, match="depth"):
        _tree_tables.Forest(np.asarray(nodes), 0, 1, False, "xgboost")


def test_archive_sizes(tmp_path):
    """Rejects changed recipe or aggregation and caps each boosted member."""
    recipe = forecast.regression(_estimator("gradient_boosting"))
    fit = forecast.fit_regression(
        _data().drop(columns="weight"), recipe, horizon=2
    )
    path = tmp_path / "point.falak"
    forecast.save_regression(fit, path)
    raw = path.read_bytes()
    (size,) = struct.unpack_from("<I", raw, 8)
    info = json.loads(raw[12 : 12 + size])
    assert info["version"] == 3
    with pytest.raises(ValueError, match="sizes"):
        persistence_schema.parse({**info, "average": True})
    with pytest.raises(ValueError, match="sizes"):
        persistence_schema.parse({**info, "tree_sizes": [256 * 511 + 1]})
    with pytest.raises(ValueError, match="Conflicting"):
        _predictor_models.decode(recipe, {"name": "ridge"})


@pytest.mark.parametrize("family", learners.OPTIONAL)
def test_preset(family, tmp_path):
    """Checks that unweighted search recipes also survive a round trip."""
    pytest.importorskip(family)
    optuna = pytest.importorskip("optuna")
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    recipe = forecast.search_preset(family)(study.ask())
    fit = forecast.fit_regression(
        _data().drop(columns="weight"), recipe, horizon=2
    )
    path = tmp_path / "point.falak"
    forecast.save_regression(fit, path)
    loaded = forecast.load_regression(path)
    assert recipes.describe(recipe.estimator) == recipes.describe(
        loaded._model.estimator
    )
    pd.testing.assert_frame_equal(fit.predict(), loaded.predict(), rtol=1e-12)


@pytest.mark.parametrize("family", ("catboost", "xgboost"))
def test_export_budget(family, monkeypatch):
    """Checks native export limits before parsing JSON."""
    pytest.importorskip(family)
    index = np.arange(20)
    model = _estimator(family).fit(index[:, None], index + 1)
    monkeypatch.setattr(tables, "_MAX_JSON", 1)
    with pytest.raises(ValueError, match="too large"):
        tables.convert(model, family)


@pytest.mark.parametrize(
    "family,params",
    [
        ("catboost", {"loss_function": "Poisson"}),
        ("xgboost", {"objective": "count:poisson"}),
    ],
)
def test_objective(family, params):
    """Checks the actual fitted objective before saving raw tree responses."""
    pytest.importorskip(family)
    index = np.arange(20)
    model = _estimator(family)
    model.params.update(params)
    model.fit(index[:, None], index + 1)
    with pytest.raises(ValueError, match="Expected"):
        tables.convert(model, family)


@pytest.mark.parametrize("family_name", ["gradient_boosting", "hist_boosting"])
def test_joint_search_archives_leaf_and_penalty_settings(family_name, tmp_path):
    """Sampled estimators must survive prediction and a full refit."""
    search = forecast.auto_search((family_name,), differences=False)
    result = forecast.tune_portfolio(
        _data().drop(columns="weight"),
        forecast.Predictor(2),
        families=search,
        windows=1,
        ensemble_windows=1,
        trials=1,
    )
    params = result.parameters["trial-1"]
    depth = f"{family_name}.max_depth"
    assert params[depth] <= 8
    if family_name == "gradient_boosting":
        assert params["gradient_boosting.min_samples_leaf"] > 1
    else:
        assert params["hist_boosting.l2_regularization"] > 0
    path = tmp_path / "boosted.falak"
    result.save(path)
    restored = forecast.PortfolioResult.load(path)
    _compare(result.predictor, restored.predictor)
    _compare(result.predictor.refit_full(), restored.predictor.refit_full())

    # Search results saved before the portable depth cap remain replayable.
    legacy = search.replay({**params, depth: 16})
    assert legacy.estimator.max_depth == 16
    with pytest.raises(ValueError, match="max_depth"):
        search.replay({**params, depth: 17})


@pytest.mark.parametrize(
    "family_name, option, invalid",
    [
        ("gradient_boosting", "min_samples_leaf", False),
        ("gradient_boosting", "min_samples_leaf", 1001),
        ("hist_gradient_boosting", "l2_regularization", np.inf),
        ("hist_gradient_boosting", "l2_regularization", 11.0),
    ],
)
def test_archive_bounds_for_optional_boosting_fields(
    family_name, option, invalid
):
    """Only scalar settings within the archive limits are accepted."""
    spec = recipes.describe(_estimator(family_name))
    assert option not in spec["parameters"]
    spec["parameters"][option] = invalid
    with pytest.raises(ValueError, match="Unsupported"):
        recipes.restore(spec)
