# SPDX-License-Identifier: SUL-1.0
"""Verifies count forecasts against regression fits and Poisson laws."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn import base
from sklearn import dummy
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import forecast
from falak_ml.forecast.count_regression import (
    poisson_model,
    poisson_quantiles,
    poisson_samples,
)

_LAG = dict(lags=(1,), windows=(), ewm=(), calendar=False)


def _frame(y, horizon=3):
    dates = pd.date_range("2025-01-01", periods=len(y) + horizon)
    frame = pd.DataFrame({"unique_id": "id", "ds": dates})
    return frame.iloc[:-horizon].assign(y=y), frame.iloc[-horizon:]


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_rates_and_quantiles_match_manual_regression(strategy):
    """Aligns each lead with the lag at its own training origin."""
    y = np.random.default_rng(13).poisson(4.5, size=49)
    history, future = _frame(y)
    future = future.iloc[::-1]
    template = pipeline.make_pipeline(
        preprocessing.StandardScaler(),
        linear_model.PoissonRegressor(max_iter=300),
    )
    expected = []
    for step in range(1, 4):
        if strategy == "stacked":
            design = np.vstack(
                [
                    np.column_stack((y[:-h], np.full(len(y) - h, h)))
                    for h in range(1, 4)
                ]
            )
            labels = np.concatenate([y[h:] for h in range(1, 4)])
            query = [[y[-1], step]]
        else:
            lead = step if strategy == "direct" else 1
            design = y[:-lead, None]
            labels = y[lead:]
            recursive = strategy == "recursive" and step > 1
            query = [[expected[-1] if recursive else y[-1]]]
        expected.append(template.fit(design, labels).predict(query).item())
    model = poisson_model(strategy=strategy, **_LAG)
    rates = model(history, future, freq="D")
    np.testing.assert_array_equal(rates.ds, future.ds)
    np.testing.assert_allclose(rates.prediction, expected[::-1])
    if strategy != "recursive":
        levels = [0.03, 0.5, 0.97]
        quantiles = poisson_quantiles(levels[::-1], strategy=strategy, **_LAG)
        rows = quantiles(history, future, freq="D")
        np.testing.assert_array_equal(rows.ds, future.ds.repeat(3))
        np.testing.assert_array_equal(rows["quantile"], levels * 3)
        np.testing.assert_array_equal(
            rows.prediction,
            stats.poisson.ppf(
                levels, np.array(expected[::-1])[:, None]
            ).ravel(),
        )


class _Last(base.RegressorMixin, base.BaseEstimator):
    """Uses the last count as the next Poisson rate."""

    def __init__(self, constant=None):
        self.constant = constant

    def fit(self, design, targets):
        """Records the training size."""
        self.size_ = (design.shape, targets.shape)
        return self

    def predict(self, design):
        """Returns lag one."""
        if self.constant is None:
            return design[:, 0]
        return np.full(len(design), self.constant)


def test_recursive_draws_update_each_path_separately():
    history, future = _frame([4, 6, 1, 9])
    template = _Last()
    model = poisson_samples(samples=500, estimator=template, seed=4, **_LAG)
    draws = model(history, future.iloc[::-1], freq="D")
    rng = np.random.default_rng(4)
    expected = [np.full(500, 9)]
    for _ in range(3):
        expected.append(rng.poisson(expected[-1]))
    np.testing.assert_array_equal(
        draws.prediction, np.concatenate(expected[:0:-1])
    )
    np.testing.assert_array_equal(draws["sample"], np.tile(np.arange(500), 3))
    assert not hasattr(template, "size_")


@pytest.mark.parametrize(
    "factory", [poisson_model, poisson_quantiles, poisson_samples]
)
def test_zero_count_boundary_and_zero_training_labels(factory):
    history, future = _frame([10] + [0] * 11)
    actual = factory(**_LAG)(history, future, freq="D")
    np.testing.assert_array_equal(actual.prediction, 0)


@pytest.mark.parametrize("factory", [poisson_quantiles, poisson_samples])
def test_restricted_panel_with_delayed_inputs(factory):
    dates = pd.date_range("2024-02-10", periods=45)
    left = pd.DataFrame(
        dict(
            unique_id="a",
            ds=dates,
            y=dates.day * 3,
            traffic=dates.day_of_week * 2.0,
            category="city",
            stores=10,
            promo=(dates.day_of_week == 2).astype(int),
            known_at=dates - pd.Timedelta(7, "D"),
            available_at=dates + pd.Timedelta(2, "D"),
        )
    )
    right = left.assign(unique_id="ab", category="town", stores=3, y=left.y / 3)
    data = pd.concat([left, right]).sample(frac=1, random_state=5)
    options = dict(
        models={"count": factory()},
        horizon=(1, 3),
        windows=1,
        known=("promo",),
        past=("traffic",),
        categorical=("category",),
        static=("stores",),
    )
    original = forecast.probabilistic(data, **options)
    assert set(original.horizon) == {1, 3}
    assert (original.prediction % 1 == 0).all()
    hidden = data.available_at >= original.origin.min()
    data.loc[hidden, ["y", "stores", "traffic"]] = 999999
    data.loc[hidden, "category"] = "unknown"
    altered = forecast.probabilistic(data, **options)
    pd.testing.assert_series_equal(original.prediction, altered.prediction)


def test_training_label_excluded_when_feature_release_is_late():
    history, future = _frame([1, 2, 3, 400, 5], 1)
    history["promo"] = 0
    stamps = history.ds - pd.Timedelta(3, "D")
    stamps.iloc[3] = history.ds.iloc[3]
    history.attrs["forecast_known_at"] = stamps
    model = poisson_model(dummy.DummyRegressor(), **_LAG)
    rate = model(history, future.assign(promo=0), freq="D")
    assert rate.prediction.item() == pytest.approx((2 + 3 + 5) / 3)


@pytest.mark.parametrize("bad", [-1, 0.5, np.inf, np.nan, 2**53, 4j, "2"])
def test_invalid_counts(bad):
    history, future = _frame([0, 1, bad, 4])
    with pytest.raises(ValueError, match="integer counts"):
        poisson_model(**_LAG)(history, future, freq="D")


@pytest.mark.parametrize("rate", [-1, np.inf, 2**53])
def test_invalid_rates(rate):
    history, future = _frame([1, 2, 3, 4])
    model = poisson_quantiles(
        estimator=_Last(constant=rate),
        **_LAG,
    )
    with pytest.raises(ValueError, match="one rate"):
        model(history, future, freq="D")


def test_rejects_invalid_controls():
    with pytest.raises(ValueError, match="scale"):
        poisson_model(scale=True)
    with pytest.raises(ValueError, match="quantiles"):
        poisson_quantiles(None)
    with pytest.raises(ValueError, match="direct"):
        poisson_quantiles(strategy="recursive")
    with pytest.raises(ValueError, match="samples"):
        poisson_samples(samples=1)
    with pytest.raises(ValueError, match="seed"):
        poisson_samples(seed=True)
    with pytest.raises(ValueError, match="observations"):
        poisson_samples()(*_frame([0, 1, 2]), freq="D")


def test_rejects_nonfinite_inverse_cdf(monkeypatch):
    monkeypatch.setattr(stats.poisson, "ppf", lambda *_: np.array([np.nan]))
    with pytest.raises(ValueError, match="finite"):
        poisson_quantiles(**_LAG)(*_frame([0, 1, 2, 3]), freq="D")
