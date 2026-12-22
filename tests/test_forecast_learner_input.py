# SPDX-License-Identifier: SUL-1.0
"""Check that per-estimator inputs match training and serving rows."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import linear_model
from sklearn import neighbors

from falak_ml import forecast


def _history():
    step = np.r_[0:32, 4:32]
    return pd.DataFrame(
        {
            "unique_id": ["a"] * 32 + ["b"] * 28,
            "ds": pd.Timestamp("2024-01-01") + pd.to_timedelta(step, "D"),
            "y": np.sin(step) + step * 0.1,
            "volume": step + 1.0,
        }
    )


def _prepare(backend, strategy="direct", *, weighted=True):
    data = _history()
    settings = {
        "horizon": (1, 3) if strategy != "recursive" else 3,
        "sample_weight": "volume" if weighted else None,
    }
    if backend == "polars":
        engine = pytest.importorskip("polars")
        panel = engine.from_pandas(data)
        return forecast.preprocess_polars(
            panel.lazy(), strategy=strategy, **settings
        )
    return forecast.preprocess_regression(
        data, forecast.regression(strategy=strategy), **settings
    )


class _Named(base.RegressorMixin, base.BaseEstimator):
    """Require named input and train the same weighted ridge on that input."""

    def __init__(self, names, backend):
        self.names = names
        self.backend = backend

    def _values(self, features):
        assert type(features).__module__.split(".")[0] == self.backend
        assert tuple(features.columns) == self.names
        return features.to_numpy()

    def fit(self, features, target, sample_weight=None, *, multiplier=1):
        """Require weights to reach the final learner through the wrapper."""
        assert sample_weight is not None
        self.fitted_ = linear_model.Ridge().fit(
            self._values(features), target, sample_weight=sample_weight
        )
        self.multiplier_ = multiplier
        return self

    def predict(self, features):
        """Fail on any unnamed or reordered prediction."""
        return self.multiplier_ * self.fitted_.predict(self._values(features))


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_extracted_batches(backend, strategy):
    """Keys, targets and weights align on sparse direct and pooled designs."""
    prepared = _prepare(backend, strategy)
    keyed = prepared.to_frame()
    columns = list(prepared.feature_names)
    named = list(prepared.iter_xy())
    arrays = list(prepared.iter_xy(as_numpy=True))
    expected = {"direct": [1, 3], "stacked": [None], "recursive": [1]}
    assert [item[0] for item in named] == expected[strategy]
    assert len(named) == len(arrays)
    for (lead, features, target, weights), batch in zip(named, arrays):
        assert batch[0] == lead
        assert list(features.columns) == columns
        rows = keyed
        if lead is not None:
            mask = keyed["horizon"] == lead
            rows = keyed[mask] if backend == "pandas" else keyed.filter(mask)
        assert len(target) == len(rows)
        weight_name = "sample_weight" if backend == "pandas" else "volume"
        target_name = "target" if backend == "pandas" else "y"
        np.testing.assert_array_equal(
            features.to_numpy(), rows[columns].to_numpy()
        )
        np.testing.assert_array_equal(target, rows[target_name])
        np.testing.assert_array_equal(weights, rows[weight_name])
        for value, array in zip((features, target, weights), batch[1:]):
            np.testing.assert_array_equal(value.to_numpy(), array)
            array[:] = -1
    assert prepared.to_frame().equals(keyed)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_named_fit_and_forecast(backend, strategy):
    """Check estimator names and forecasts at training and prediction time."""
    prepared = _prepare(backend, strategy)
    source = _Named(prepared.feature_names, backend)
    named = prepared.frame_regressor(source)
    ridge = linear_model.Ridge()
    if backend == "polars":
        fit = prepared.fit({"custom": named}, fitted=True)
        reference = prepared.fit({"custom": ridge}, fitted=True)
    else:
        fit = prepared.fit(named, fitted=True)
        reference = prepared.fit(ridge, fitted=True)
    assert not hasattr(source, "fitted_")
    np.testing.assert_allclose(
        fit.predict()["prediction"], reference.predict()["prediction"]
    )


def test_polars_fit_options():
    """Named step options reach the specific learner in a multi-model fit."""
    prepared = _prepare("polars")
    source = _Named(prepared.feature_names, "polars")
    fit = prepared.fit(
        {
            "regular": linear_model.Ridge(),
            "custom": prepared.frame_regressor(source),
        },
        fit_kwargs={"custom": {"estimator__multiplier": 2}},
    )
    rows = fit.predict()
    np.testing.assert_allclose(
        rows.filter(model="custom")["prediction"],
        2 * rows.filter(model="regular")["prediction"],
    )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_missing_weight_and_validation(backend):
    """Do not invent weights or claim that unsupported estimators use them."""
    prepared = _prepare(backend, weighted=False)
    for use_arrays in [False, True]:
        assert all(
            weights is None
            for _, _, _, weights in prepared.iter_xy(as_numpy=use_arrays)
        )
    with pytest.raises(TypeError, match="as_numpy"):
        list(prepared.iter_xy(as_numpy=1))
    with pytest.raises(ValueError, match="regressor"):
        prepared.frame_regressor(linear_model.LogisticRegression())
    weighted = _prepare(backend)
    learner = weighted.frame_regressor(neighbors.KNeighborsRegressor())
    with pytest.raises(ValueError, match="sample_weight"):
        weighted.fit({"model": learner} if backend == "polars" else learner)
