# SPDX-License-Identifier: SUL-1.0
"""Portable regression inference with retained, worker-local histories."""

import pandas as pd
import pytest
from sklearn import ensemble, linear_model, neighbors, pipeline, preprocessing

from falak_ml import forecast
from falak_ml.forecast import _forest_pack
from falak_ml.forecast import _ridge_checkpoint as checkpoints
from falak_ml.forecast import _ridge_stream as stream
from falak_ml.forecast import worker_regression
from tests import test_forecast_ridge_buffers as cases


def _trained(estimator, strategy="direct"):
    """Uses transformed targets and a disjoint training series."""
    return forecast.fit_regression(
        cases.observations("train", "2024-01-01", 60),
        forecast.transform(
            forecast.regression(estimator, strategy=strategy, scale=True),
            log1p=True,
            differences=(1, 3),
        ),
        horizon=3,
        static=("site",),
        known=("promo",),
        past=("rain",) if strategy != "recursive" else (),
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
@pytest.mark.parametrize(
    "estimator,name",
    [
        (linear_model.LinearRegression(), "linear"),
        (linear_model.Lasso(alpha=0.05), "linear"),
        (linear_model.ElasticNet(alpha=0.1), "linear"),
        (
            pipeline.make_pipeline(
                preprocessing.StandardScaler(),
                linear_model.HuberRegressor(max_iter=2000),
            ),
            "linear",
        ),
        (
            pipeline.make_pipeline(
                preprocessing.StandardScaler(with_mean=False),
                linear_model.Ridge(),
            ),
            "linear",
        ),
        (
            ensemble.ExtraTreesRegressor(n_estimators=4, random_state=12),
            "forest",
        ),
        (
            ensemble.RandomForestRegressor(n_estimators=3, random_state=2),
            "forest",
        ),
        (
            ensemble.GradientBoostingRegressor(n_estimators=6, random_state=1),
            "gradient_boosting",
        ),
    ],
)
def test_reload(tmp_path, estimator, name, strategy):
    """Compares restored incremental predictions against native estimators."""
    trained = _trained(estimator, strategy)
    frame = cases.observations("a", "2025-01-01", 30)
    initial = stream.core(trained, regression=True)
    with pytest.raises(TypeError, match="Ridge"):
        stream.core(trained)
    state = initial.start(frame.iloc[:16])
    codec = checkpoints.Codec(initial, checkpoints.stamp(1))
    record = codec.pack("a", state)

    path = tmp_path / "fit"
    forecast.save_regression(trained, path)
    reloaded = stream.core(forecast.load_regression(path), regression=True)
    restored = checkpoints.Codec(reloaded, checkpoints.header(record)).restore(
        "a", record
    )
    advanced = reloaded.advance("a", restored, frame.iloc[16:21])
    cases.check(
        reloaded.predict("a", advanced, 2, cases.future(frame, 21)),
        cases.expected(trained, [frame], [21]).assign(model=name),
    )


def test_checkpoints_of_earlier_releases(monkeypatch):
    """They name the unrounded thresholds of a forest."""
    estimator = ensemble.ExtraTreesRegressor(n_estimators=3, random_state=2)
    core = stream.core(_trained(estimator), regression=True)
    frame = cases.observations("a", "2025-01-01", 30)
    codec = checkpoints.Codec(core, checkpoints.stamp(1))
    recent = codec.pack("a", core.start(frame.iloc[:16]))
    with monkeypatch.context() as context:
        context.setattr(_forest_pack, "rounded", lambda nodes: nodes)
        codec = checkpoints.Codec(core, checkpoints.header(recent))
        record = codec.pack("a", core.start(frame.iloc[:16]))
    assert record != recent
    codec = checkpoints.Codec(core, checkpoints.header(record))
    for saved in (record, recent):
        assert codec.restore("a", saved).origin == frame["ds"].iloc[16]


def test_ridge_labels():
    """Keeps the specialized API label and normalizes generic coefficients."""
    trained = _trained(linear_model.Ridge())
    frame = cases.observations("a", "2025-01-01", 30)
    reference = cases.expected(trained, [frame], [16])
    for generic, name in ((False, "ridge"), (True, "linear")):
        core = stream.core(trained, regression=generic)
        state = core.start(frame.iloc[:16])
        cases.check(
            core.predict("a", state, 2, cases.future(frame, 16)),
            reference.assign(model=name),
        )


def test_model_identity():
    """Rejects a different forest of the same dimensions and training dates."""

    def train(seed):
        estimator = ensemble.ExtraTreesRegressor(
            n_estimators=3, random_state=seed
        )
        return stream.core(_trained(estimator), regression=True)

    left, right = train(1), train(2)
    frame = cases.observations("a", "2025-01-01", 16)
    snapshot = checkpoints.stamp(1)
    record = checkpoints.Codec(left, snapshot).pack("a", left.start(frame))
    with pytest.raises(ValueError, match="checksum|model"):
        checkpoints.Codec(right, snapshot).restore("a", record)


@pytest.mark.parametrize(
    "predict",
    [
        worker_regression.predict_ray_regression,
        worker_regression.predict_spark_regression,
    ],
)
def test_unsupported(predict):
    """Checks model types before contacting the cluster."""
    with pytest.raises(TypeError, match="portable tree"):
        predict(None, fitted=_trained(neighbors.KNeighborsRegressor()))


def check_remote(start, predict, partition, collect):
    """Exercises score, predict, update and resume on real worker partitions."""
    trained = _trained(
        ensemble.RandomForestRegressor(n_estimators=4, random_state=6)
    )
    frames = [cases.observations(uid, "2025-01-01", 30) for uid in "ab"]
    linear = _trained(
        pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge()
        )
    )
    known = [cases.future(f, 28) for f in frames]
    future = partition(known)
    for model, name in ((trained, "forest"), (linear, "linear")):
        scored = collect(
            predict(partition(frames), fitted=model, horizon=2, n_windows=1)
        )
        assert set(scored["model"]) == {name}
        local = model.transfer(pd.concat([f.iloc[:28] for f in frames]))
        expected = local.predict(2, future=pd.concat(known))
        cases.check(scored, expected[["unique_id", "ds", "prediction"]].copy())
    local = trained.transfer(pd.concat([f.iloc[:23] for f in frames]))
    local.update(pd.concat([f.iloc[23:28] for f in frames]))
    expected = local.predict(2, future=pd.concat(known))
    states = []
    try:
        states.append(
            start(partition([f.iloc[:23] for f in frames]), fitted=trained)
        )
        states.append(
            states[-1].update(partition([f.iloc[23:28] for f in frames]))
        )
        states.append(
            start(states[-1].checkpoint(), fitted=trained, resume=True)
        )
        for state in states[1:]:
            cases.check(
                collect(state.predict(horizon=2, future=future)),
                expected.assign(model="forest"),
            )
    finally:
        for state in states:
            if hasattr(state, "unpersist"):
                state.unpersist(blocking=True)
