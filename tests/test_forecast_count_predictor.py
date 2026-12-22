# SPDX-License-Identifier: SUL-1.0
"""Count models in the catalog, predictor and archive."""

import dataclasses
import functools

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import forecast
from falak_ml.forecast import _local_recipes


def _sales():
    """Generates intermittent sales with two different event responses."""
    step = np.arange(49)
    return pd.concat(
        [
            pd.DataFrame(
                dict(
                    unique_id=str(key),
                    ds=pd.date_range("2025-01-01", periods=49),
                    y=(step % 3) * (1 + key * (step % 2)),
                    event=step % 2,
                    known_at=pd.Timestamp("2024-01-01"),
                )
            )
            for key in (1, 3)
        ],
        ignore_index=True,
    )


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("poisson", {}),
        ("poisson", dict(strategy="stacked")),
        ("poisson", dict(strategy="recursive")),
        ("hurdle", {}),
        ("negative_binomial", {}),
        ("negative_binomial", dict(dispersion=0.2, penalty=0.04)),
    ],
)
def test_round_trip(name, options, tmp_path):
    """Restored models preserve custom lags, covariates and pooled fits."""
    options.update(lags=(1, 3), windows=(4,), ewm=(0.5,), calendar=False)
    info = forecast.model_capabilities(name, **options)
    assert info.family == "count"
    assert info.known and info.predictor and info.persistence and info.refit
    recursive = info.strategy == "recursive"
    assert info.minimum_history(3) == (5 if recursive else 7)
    assert bool(info.samples) == (name != "poisson" or recursive)
    assert bool(info.quantiles) == (not recursive)
    rows = _sales()
    model = forecast.model(name, **options)
    predictor = forecast.Predictor(3, known=("event",)).fit_single(rows, model)
    future = predictor.make_future_dataframe().assign(
        event=[0, 1, 0] * 2, known_at=pd.Timestamp("2024-01-01")
    )
    expected = model(
        rows.drop(columns="known_at"), future.drop(columns="known_at"), freq="D"
    )
    result = predictor.predict(future)
    np.testing.assert_allclose(result.prediction, expected.prediction)
    path = tmp_path / "sales"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict(future), result)
    assert not restored.predict(future.assign(event=1)).equals(result)


def test_leaderboard(tmp_path):
    """One forecast comparison can include all three count models."""
    models = {
        name: forecast.model(name)
        for name in ("poisson", "hurdle", "negative_binomial")
    }
    predictor = forecast.Predictor(2).fit(
        _sales().drop(columns=["event", "known_at"]), models, windows=2
    )
    path = tmp_path / "contest"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    for name in models:
        pd.testing.assert_frame_equal(
            predictor.predict(model=name), restored.predict(model=name)
        )


def test_estimator_changes():
    """Custom pipelines cannot be silently replaced by built-in estimators."""
    custom = pipeline.make_pipeline(
        preprocessing.StandardScaler(),
        linear_model.PoissonRegressor(max_iter=300, alpha=0.4),
    )
    for name, options in (
        ("poisson", {"estimator": custom}),
        ("hurdle", {"size": custom}),
        ("hurdle", {"occurrence": linear_model.LogisticRegression()}),
    ):
        info = forecast.model_capabilities(name, **options)
        assert not info.persistence and not info.predictor
    model = forecast.hurdle_model()
    for other in (
        forecast.poisson_quantiles([0.1, 0.9]),
        forecast.hurdle_samples(samples=5),
        dataclasses.replace(model, train=print),
        dataclasses.replace(
            model, train=functools.partial(print, dispersion=0)
        ),
    ):
        assert not _local_recipes.is_local(other)
