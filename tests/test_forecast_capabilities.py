# SPDX-License-Identifier: SUL-1.0
"""Checks preflight metadata against point, fit and persistence APIs."""

import dataclasses
import functools
import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn import neighbors
from sklearn import tree

from falak_ml import forecast
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import checkpoints
from falak_ml.forecast import hub


def _data(count):
    """Creates a single series long enough for the requested fit."""
    return pd.DataFrame(
        {
            "unique_id": "store",
            "ds": pd.date_range("2025-01-01", periods=count),
            "y": np.arange(count, dtype=float),
        }
    )


def test_discover_without_fitting():
    """Every companion is a public function and no trainer is left out."""
    names = forecast.model_names()
    assert {
        "mfles",
        "sarimax",
        "varmax",
        "state_space_arima",
        "state_space_varima",
    } <= set(names)
    for name in names:
        info = forecast.model_capabilities(name)
        assert isinstance(info, forecast.ModelCapabilities)
        assert info.name == name
        info.validate()
        for function in (info.samples, info.quantiles, info.finetune):
            if function:
                assert callable(getattr(forecast, function))
        trainer = f"finetune_{name}"
        assert (info.finetune == trainer) == hasattr(forecast, trainer)
    with pytest.raises(dataclasses.FrozenInstanceError):
        forecast.model_capabilities("naive").known = True


@pytest.mark.parametrize(
    ("name", "options", "count"),
    [
        ("ridge", {"lags": (1, 8), "strategy": "direct"}, 11),
        ("ridge", {"strategy": "recursive"}, 8),
        ("ridge", {"strategy": "stacked"}, 10),
        ("seasonal", {"period": 4}, 4),
        ("moving_average", {"window": 5}, 5),
        ("lag_regression", {"strategy": "direct"}, 10),
        ("rolling_drift", {"window": 6}, 6),
        ("aggregate_baseline", {"window": 9}, 9),
        ("kernel_npts", {"period": 4}, 4),
        ("auto_seasonal", {}, 1),
        ("holt_winters", {"period": 3}, 6),
        ("pretrained", {}, 28),
    ],
)
def test_minimum_matches_point_forecast(name, options, count):
    """Reproduces the boundary with two requested leads plus one bridge."""
    info = forecast.model_capabilities(name, **options)
    assert info.minimum_history(2, bridge=1) == count
    info.validate(history=count, horizon=2, bridge=1)
    reason = "released rows" if count > 1 else "positive integer"
    with pytest.raises(ValueError, match=reason):
        info.validate(history=count - 1, horizon=2, bridge=1)

    recipe = forecast.model(name, **options)
    data = _data(count + 3)
    history, future = data.iloc[:count], data.iloc[count:].drop(columns="y")
    assert len(recipe(history, future, freq="D")) == 3
    with pytest.raises(ValueError):
        recipe(history.iloc[1:], future, freq="D")


@pytest.mark.parametrize(
    ("flag", "options"),
    [
        ("sample_weight", {"sample_weight": "weight"}),
        (
            "known_by_horizon",
            {"known": ("x",), "known_by_horizon": {1: ("x",)}},
        ),
    ],
)
def test_local_predictor_guards(flag, options):
    """Local candidates reject these options even in a mixed panel."""
    info = forecast.model_capabilities("naive")
    assert info.refit
    info.validate(predictor=True, persistence=True)
    data = _data(35).assign(weight=1.0, x=2.0, known_at="2024-01-01")
    models = {"naive": forecast.model("naive")}
    with pytest.raises(ValueError, match=flag):
        info.validate(predictor=True, **{flag: True})
    with pytest.raises(ValueError, match=flag):
        forecast.Predictor(2, **options).fit(data, models, windows=2)
    predictor = forecast.Predictor(2).fit(_data(35), models, windows=2)
    assert len(predictor.predict()) == 2


def test_regression_limits(tmp_path):
    """Checks estimator support separately from archivable features."""
    info = forecast.model_capabilities("ridge")
    info.validate(sample_weight=True, past=True, static=True, categorical=True)
    assert info.persistence
    with pytest.raises(ValueError, match="stacked"):
        info.validate(horizon=1, bridge=1, past=True)
    direct = forecast.model_capabilities("ridge", strategy="direct")
    direct.validate(known=True, known_by_horizon=True, horizon=3, past=True)
    with pytest.raises(ValueError, match="requires known"):
        direct.validate(known=False, known_by_horizon=True)
    knn = forecast.model_capabilities("knn")
    assert not knn.sample_weight and knn.persistence
    options = {"transforms": {3: lambda values: values.mean(axis=1)}}
    assert not forecast.model_capabilities("ridge", **options).persistence
    model = forecast.model("ridge", **options)
    fitted = forecast.Predictor(1).fit(_data(35), {"ridge": model}, windows=2)
    with pytest.raises(ValueError, match="custom callable"):
        fitted.save(tmp_path / "custom.zip", data_only=True)


def test_kalman_series_binding():
    """Observation rows bind a fixed number of series."""
    system = forecast.KalmanSystem(
        transition=np.eye(2),
        observation=np.eye(2),
        process_cov=np.eye(2),
        observation_cov=np.eye(2),
        initial_mean=np.zeros(2),
        initial_cov=np.eye(2),
        series=("a", "b"),
    )
    info = forecast.model_capabilities("kalman", system=system)
    info.validate(joint=True, n_series=2, samples=True, quantiles=True)
    with pytest.raises(ValueError, match="at most"):
        info.validate(n_series=3)
    with pytest.raises(ValueError, match="at least"):
        info.validate(n_series=1)
    assert info.predictor and info.persistence and info.refit


def test_vector_and_scalar_features():
    """Distinguishes optional, required and ignored inputs."""
    info = forecast.model_capabilities("varima")
    info.validate(known=True, joint=True, n_series=3)
    with pytest.raises(ValueError, match="at least"):
        info.validate(n_series=1)
    info = forecast.model_capabilities("sarimax", covariates=True)
    assert info.extra == "diagnostics"
    info.validate(quantiles=True, known=True)
    with pytest.raises(ValueError, match="requires known"):
        info.validate(known=False)
    with pytest.raises(ValueError, match="support known"):
        forecast.model_capabilities("seasonal").validate(known=True)
    assert forecast.model_capabilities("arima").known


def test_networks():
    """Validation reserves full blocks, including in probabilistic fits."""
    info = forecast.model_capabilities(
        "gru",
        context=10,
        block_size=3,
        validation_windows=2,
        likelihood="student_t",
    )
    assert info.minimum_history(11) == 19
    info.validate(
        samples=True, quantiles=True, predictor=True, persistence=True
    )
    assert info.samples == "neural_samples"
    assert info.packages == ("torch",)
    with pytest.raises(ValueError, match="samples"):
        forecast.model_capabilities("gru").validate(samples=True)
    quantile = forecast.model_capabilities("gru", likelihood="quantile")
    assert quantile.quantiles == "neural_quantiles"


def test_checkpoints():
    """Metadata lookup must work without downloads or a license decision."""
    for name in ("timesfm3", "tirex"):
        assert forecast.model_capabilities(name).restricted
    info = forecast.model_capabilities(
        "chronos", covariates=True, cross_learning=True
    )
    assert info.minimum_history() is None
    info.validate(quantiles=True, known=True, joint=True)
    # Past inputs alone are enough.
    info.validate(known=False, past=True)
    assert info.finetune == "finetune_chronos"
    plain = forecast.model_capabilities("chronos")
    assert not plain.known and not plain.past
    assert forecast.model_capabilities("toto").extra == "toto"


def test_option_checks():
    """Factory and preflight both reject invalid input."""
    for name in ("absent", None):
        with pytest.raises(ValueError):
            forecast.model_capabilities(name)
    with pytest.raises(ValueError, match="strategy"):
        forecast.model_capabilities("ridge", strategy="missing")
    info = forecast.model_capabilities("seasonal")
    for options in (
        {"history": -1},
        {"horizon": 0},
        {"bridge": -1},
        {"bridge": True},
        {"known": "yes"},
        {"sample_weight": 1},
    ):
        with pytest.raises(ValueError):
            info.validate(**options)


@pytest.mark.parametrize(
    "name", ["huber", "knn", "svr", "boosting", "hist_boosting"]
)
def test_portable_models(name):
    """Catalog defaults have a numeric representation for saved ensembles."""
    assert forecast.model_capabilities(name).persistence


@pytest.mark.parametrize(
    "name, options",
    [
        ("knn", {"metric": "cosine"}),
        ("svr", {"kernel": "precomputed"}),
        ("hist_boosting", {"max_leaf_nodes": 100}),
    ],
)
def test_custom_archive_limits(name, options):
    """An unsupported setting can remove a default persistence capability."""
    info = forecast.model_capabilities(name, estimator_kwargs=options)
    assert not info.persistence


@pytest.mark.parametrize(
    "name",
    ["holt_winters", "prophet", "arima", "auto_arima", "npts", "kernel_npts"],
)
def test_distribution_companions(name):
    """Point recipes link to the correct distribution entry points."""
    info = forecast.model_capabilities(name)
    info.validate(samples=True, quantiles=True)
    assert info.samples == f"{name}_samples"
    if name in {"arima", "auto_arima", "npts", "kernel_npts"}:
        assert info.quantiles == f"{name}_quantiles"
    else:
        assert info.quantiles == info.samples


@pytest.mark.parametrize("name", ["forest", "random_forest"])
def test_forest_strategy(name):
    """Recursion draws sample paths and direct methods use leaf weights."""
    recursive = forecast.model_capabilities(name, strategy="recursive")
    assert recursive.samples == "forest_samples"
    assert recursive.quantiles is None
    for strategy in ("stacked", "direct"):
        info = forecast.model_capabilities(name, strategy=strategy)
        assert info.samples is None
        assert info.quantiles == "forest_quantiles"


def test_shifted_neural_windows():
    """Shifted training needs gap rows and cannot cross a second block."""
    info = forecast.model_capabilities(
        "gru",
        context=8,
        block_size=3,
        output_chunk_shift=2,
        validation_windows=1,
    )
    assert info.minimum_history(3) == 16
    info.validate(horizon=3, history=16)
    with pytest.raises(ValueError, match="at most"):
        info.validate(horizon=4)
    with pytest.raises(ValueError, match="at most"):
        info.validate(horizon=3, bridge=1)
    with pytest.raises(ValueError, match="predictor"):
        info.validate(predictor=True)


def test_packaged_weights():
    """The packaged model needs no reference to other files."""
    info = forecast.model_capabilities("pretrained")
    info.validate(predictor=True, persistence=True)
    assert info.local_checkpoint is None and info.published_checkpoint is None


@pytest.mark.parametrize("name", sorted(checkpoints.NAMES))
def test_external_weights(name, tmp_path, monkeypatch):
    """Every family is stored and reloaded once a recipe names its weights."""
    info = forecast.model_capabilities(name)
    info.validate(predictor=True, persistence=True)
    assert info.local_checkpoint == "checkpoint_model"
    assert any("checkpoint_model to save" in note for note in info.notes)
    factories = checkpoints._FACTORIES  # pylint: disable=protected-access

    @functools.wraps(factories[name])
    def factory(*_, **__):
        return forecast.model("naive")

    monkeypatch.setitem(factories, name, factory)
    options = {"acknowledge_license": True} if info.restricted else {}
    for filename in ("config.json", "model.safetensors", "model.ckpt"):
        (tmp_path / filename).write_bytes(b"{}")
    if name == "tirex":
        options["sha256"] = hashlib.sha256(b"{}").hexdigest()
    model = forecast.checkpoint_model(name, tmp_path, **options)
    predictor = forecast.Predictor(2).fit(_data(20), {name: model}, windows=2)
    predictor.save(tmp_path / "saved", data_only=True)
    restored = forecast.Predictor.load(tmp_path / "saved", checkpoints=[model])
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())


@pytest.mark.parametrize("name", sorted(checkpoints.NAMES))
def test_published_weights(name):
    """Only families that hub_model accepts name it."""
    info = forecast.model_capabilities(name)
    if name not in hub.NAMES:
        assert info.published_checkpoint is None
        with pytest.raises(ValueError, match="model family"):
            forecast.hub_model(name, "any/model")
        return
    assert info.published_checkpoint == "hub_model"
    revisions = hub._FAMILIES[name][2]  # pylint: disable=protected-access
    model = forecast.hub_model(name, next(iter(revisions)))
    recipe = _local_recipes.encode(model)
    assert _local_recipes.encode(_local_recipes.decode(recipe)) == recipe


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_pooled_features_in_catalog(strategy, tmp_path):
    """Pooled feature configurations survive managed model deployment."""
    options = dict(strategy=strategy, rolling=[4], expanding=True, ewm=0.25)
    info = forecast.model_capabilities("lag_regression", **options)
    assert info.sample_weight and info.persistence and info.predictor
    model = forecast.model("lag_regression", **options)
    predictor = forecast.Predictor(3).fit_single(_data(60), model)
    path = tmp_path / "pooled"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())


def test_lag_estimator_capabilities():
    """The estimator controls archive support and sample weighting."""
    unweighted = forecast.model_capabilities(
        "lag_regression", estimator=neighbors.KNeighborsRegressor()
    )
    assert not unweighted.sample_weight and unweighted.persistence
    custom = forecast.model_capabilities(
        "lag_regression", estimator=tree.DecisionTreeRegressor()
    )
    assert custom.sample_weight and not custom.persistence
