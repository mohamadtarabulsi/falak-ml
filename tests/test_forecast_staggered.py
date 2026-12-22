# SPDX-License-Identifier: SUL-1.0
"""Independent oracles for pooling series with staggered endpoints."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base, dummy

from falak_ml.forecast.fitted import fit_regression
from falak_ml.forecast.pooled_lags import lag_regression
from falak_ml.forecast.regression import regression
from falak_ml.forecast.scoring import scores
from falak_ml.forecast.staggered import (
    backtest_staggered,
    predict_staggered,
)


class _FeatureCount(base.RegressorMixin, base.BaseEstimator):
    """Exposes the actual number of fitted features in a prediction."""

    def fit(self, features, targets):
        """Records fitted dimensions for every nonempty training matrix."""
        assert len(features) == len(targets) > 0
        self.width_ = features.shape[1]
        return self

    def predict(self, features):
        """Checks feature parity and returns the design width."""
        assert features.shape[1] == self.width_
        return np.full(len(features), self.width_)


def _model(strategy="recursive", estimator=None):
    """Makes a model with exactly one lag and no target normalization."""
    return regression(
        dummy.DummyRegressor() if estimator is None else estimator,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        strategy=strategy,
    )


def _rows(key, size, start="2025-01-01", freq="D"):
    """Generates deterministic labels at two different scales."""
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range(start, periods=size, freq=freq),
            "y": np.arange(1, size + 1) * (1.0 if key == "a" else 10.0),
        }
    )


def _panel(a=4, b=6):
    return pd.concat([_rows("a", a), _rows("b", b)], ignore_index=True)


def test_pools_only_labels_available_to_each_request(tmp_path):
    """Earlier requests never see the newer series' final observations."""
    data = _panel().sample(frac=1, random_state=17)
    path = tmp_path / "history.csv"
    data.to_csv(path, index=False)
    result = predict_staggered(path, _model())
    early = [2, 3, 4, 20, 30, 40]
    np.testing.assert_allclose(
        result.prediction, [np.mean(early), np.mean(early + [50, 60])]
    )
    assert result.origin.dt.day.tolist() == [5, 7]
    assert result.reference.tolist() == [4, 60]
    assert result.n_train.tolist() == [4, 6]
    data.loc[data.ds.dt.day > 4, "y"] = 50_000
    changed = predict_staggered(data, _model())
    pd.testing.assert_frame_equal(result.iloc[:1], changed.iloc[:1])
    assert changed.prediction.iloc[-1] != result.prediction.iloc[-1]


def test_disjoint_series_relearn_categories_and_retain_older_history():
    """An ID that has yet to start cannot change the feature vocabulary."""
    data = pd.concat([_rows("b", 3, "2025-02-01"), _rows("a", 4)])
    data["region"] = data.unique_id
    result = predict_staggered(
        data, _model(estimator=_FeatureCount()), categorical=["region"]
    )
    assert result.prediction.tolist() == [2, 3]
    means = predict_staggered(data, _model())
    assert means.prediction.tolist() == [3, np.mean([2, 3, 4, 20, 30])]


def test_unpublished_donor_label_blocks_later_observations():
    """Publication exactly at origin is too late even on a donor series."""
    data = _panel()
    data["available_at"] = data.ds
    data.loc[6, "available_at"] = pd.Timestamp("2025-01-05")
    data = data.sample(frac=1, random_state=12)
    result = predict_staggered(data, _model())
    # At the later origin, b3 is released. Training on b4 or b5 would
    # require b3 to have been released strictly before those dates.
    np.testing.assert_allclose(
        result.prediction,
        [np.mean([2, 3, 4, 20]), np.mean([2, 3, 4, 20, 30, 60])],
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_individual_publication_bridges_at_shared_origin(strategy):
    """Cross-checks eligible examples for each effective forecast lead."""
    data = _panel(6)
    data["available_at"] = data.ds
    data.loc[4, "available_at"] = pd.Timestamp("2025-01-07")
    result = predict_staggered(data, _model(strategy), horizon=2)
    assert result.train_end.dt.day.tolist() == [4, 4, 6, 6]
    assert result.origin.dt.day.tolist() == [7] * 4
    assert result.ds.dt.day.tolist() == [7, 8, 7, 8]
    assert result.horizon.tolist() == [1, 2, 1, 2]
    assert result.bridge.tolist() == [2, 2, 0, 0]
    assert result.reference.tolist() == [4, 4, 60, 60]
    assert result.n_train.tolist() == [4, 4, 6, 6]
    leads = [
        [2, 3, 4, 20, 30, 40, 50, 60],
        [3, 4, 30, 40, 50, 60],
        [4, 40, 50, 60],
        [50, 60],
    ]
    if strategy == "recursive":
        expected = np.mean(leads[0])
    elif strategy == "direct":
        expected = [np.mean(leads[i]) for i in (2, 3, 0, 1)]
    else:
        expected = np.concatenate(leads).mean()
    np.testing.assert_allclose(result.prediction, expected)
    data.loc[4:5, "y"] = 99_999
    pd.testing.assert_frame_equal(
        result, predict_staggered(data, _model(strategy), horizon=2)
    )


@pytest.mark.parametrize(
    "model",
    [
        None,
        regression(strategy="stacked"),
        lag_regression(strategy="direct", expanding=True, ewm=0.5),
    ],
)
def test_agrees_with_ordinary_pooled_forecaster_for_equal_ends(model):
    """Checks scaled, calendar, category, lag and rolling features."""
    data = _panel(15, 15).iloc[2:].copy()
    data["size"] = data.unique_id.map({"a": 5, "b": 10})
    data["region"] = data.unique_id.map({"a": 8, "b": 1})
    kwargs = dict(horizon=3, static=["size"], categorical=["region"])
    baseline = fit_regression(data, model, **kwargs).predict()
    result = predict_staggered(data, model, **kwargs)
    pd.testing.assert_frame_equal(result[baseline.columns], baseline)


def test_backtest_counts_from_each_end_and_keeps_overlapping_forecasts():
    """Results include the released reference and realized evaluation rows."""
    data = _panel(7, 9)
    result = backtest_staggered(data, _model(), horizon=2, windows=2, step=1)
    for key, offset in (("a", 0), ("b", 2)):
        part = result[result.unique_id == key]
        assert (
            part.origin.dt.day.tolist() == [5 + offset] * 2 + [6 + offset] * 2
        )
        assert part.ds.dt.day.tolist() == [d + offset for d in (5, 6, 6, 7)]
        factor = 1 if key == "a" else 10
        np.testing.assert_equal(part.actual.to_numpy(), part.ds.dt.day * factor)
    assert (result.available_at > result.ds).all()
    assert scores(result, by=["unique_id"], direction=True).n.tolist() == [4, 4]
    data.loc[data.ds.dt.day >= 5, "y"] = 0
    changed = backtest_staggered(data, _model(), horizon=2, windows=2, step=1)
    assert changed.prediction.iloc[0] == result.prediction.iloc[0]
    assert changed.actual.iloc[0] != result.actual.iloc[0]


def test_uses_each_issue_time_for_known_features_including_delay():
    """Features published during a delay can be used for current predictions."""
    data = _panel()
    data["available_at"] = data.ds
    data.loc[3, "available_at"] = pd.Timestamp("2025-01-05")
    data["price"] = 42
    data["known_at"] = data.ds - pd.Timedelta(2, "D")
    future = data.iloc[[3, 9]].drop(columns=["y", "available_at"]).copy()
    future["known_at"] = future.ds + pd.Timedelta(1, "h")
    future["ds"] += pd.Timedelta(1, "D")
    kwargs = dict(known=["price"], future=future)
    result = predict_staggered(data, _model(), **kwargs)
    assert result.bridge.tolist() == [1, 0]
    future.loc[3, "known_at"] = future.loc[3, "ds"]
    with pytest.raises(ValueError, match="strictly before"):
        predict_staggered(data, _model(), **kwargs)
    data.loc[3, "known_at"] = data.loc[3, "ds"]
    with pytest.raises(ValueError, match="strictly before"):
        backtest_staggered(data, _model(), windows=1, known=["price"])


def test_monthly_origins_and_optional_future_keys():
    """Anchored frequencies advance through the calendar, including leap day."""
    data = _rows("a", 3, "2023-12-01", "MS")
    future = _rows("a", 2, "2024-03-01", "MS").drop(columns="y")
    values = predict_staggered(
        data, _model(), freq="MS", horizon=2, future=future
    )
    assert values.ds.tolist() == future.ds.tolist()
    assert values.origin.tolist() == [future.ds.iloc[0]] * 2


def test_rejects_ambiguous_or_incomplete_forecasts():
    """Invalid grids or inputs cannot fall back to padded examples."""
    data = _panel()
    future = data.drop(columns="y")
    with pytest.raises(ValueError, match="contiguous"):
        predict_staggered(data.drop(index=2))
    with pytest.raises(ValueError, match="observed"):
        predict_staggered(data.assign(y=np.nan))
    with pytest.raises(ValueError, match="constant"):
        predict_staggered(data.assign(x=data.y), static=["x"])
    with pytest.raises(ValueError, match="available_at"):
        predict_staggered(data.assign(available_at="2024-01-01"))
    with pytest.raises(ValueError, match="exactly one"):
        predict_staggered(data, future=future)
    with pytest.raises(ValueError, match="without y"):
        predict_staggered(data, future=data)
    with pytest.raises(ValueError, match="future rows"):
        predict_staggered(
            data.assign(price=1, known_at=data.ds), known=["price"]
        )
    with pytest.raises(TypeError, match="regression"):
        predict_staggered(data, dummy.DummyRegressor())


def test_rejects_infeasible_leads_and_missing_history():
    """A short requesting series cannot borrow a donor's missing lags."""
    data = _panel()
    with pytest.raises(ValueError, match="Not enough history"):
        backtest_staggered(data, windows=3, horizon=2)
    with pytest.raises(ValueError, match="Insufficient released"):
        predict_staggered(
            data.assign(region=data.unique_id), categorical=["region"]
        )
    delayed = data.assign(available_at=data.ds)
    delayed.loc[0, "available_at"] = pd.Timestamp("2025-01-06")
    with pytest.raises(ValueError, match="Insufficient released"):
        predict_staggered(delayed, _model())
    with pytest.raises(ValueError, match="direct or stacked"):
        predict_staggered(
            data.assign(x=data.y), _model(), horizon=2, past=["x"]
        )
    with pytest.raises(ValueError, match="No training examples"):
        predict_staggered(data, _model("direct"), horizon=5)
