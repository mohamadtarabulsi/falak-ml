# SPDX-License-Identifier: SUL-1.0
"""Verifies pooled examples, feature availability and selected lead times."""

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy
from sklearn import linear_model

from falak_ml import forecast


def _sales(lengths=(13, 8, 2, 13), freq="D"):
    """Includes one short shop with enough history only for prediction."""
    rng = np.random.default_rng(37)
    parts = []
    for index, length in enumerate(lengths):
        dates = pd.date_range(end="2025-04-30", periods=length, freq=freq)
        parts.append(
            pd.DataFrame(
                {
                    "ds": dates,
                    "unique_id": str(index),
                    "y": rng.normal(index * 3, 2, length),
                    "region": "east" if index % 2 == 0 else "west",
                    "class_id": 2 if index == 0 else 1,
                    "area": 15 + index,
                    "visitors": rng.uniform(2, 8, length),
                    "promo": rng.integers(0, 2, length),
                    "known_at": pd.Timestamp("2020-01-01"),
                    "available_at": dates,
                }
            )
        )
    data = pd.concat(parts, ignore_index=True)
    data["region"] = pd.Categorical(data.region, ["west", "unused", "east"])
    return data


def _model(strategy="stacked"):
    return forecast.regression(
        linear_model.Ridge(),
        lags=(1, 2),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        strategy=strategy,
    )


def _example(records, index, promo, lead):
    """Builds one explicit training example in the regressor's column order."""
    row = records[index]
    return [
        row.y,
        records[index - 1].y,
        row.visitors,
        row.area,
        row.region == "east",
        row.region == "west",
        row.class_id == 1,
        row.class_id == 2,
        promo,
        lead,
    ]


def test_stacked_sparse_design_against_explicit_windows():
    data = _sales()
    data.loc[1, "available_at"] = data.ds.iloc[4]
    data.loc[8, "known_at"] = data.ds.iloc[6]
    leads = (2, 4)
    fitted = forecast.fit_regression(
        data.sample(frac=1, random_state=7),
        _model(),
        horizon=leads,
        categorical=["region", "class_id"],
        static=["area"],
        past=["visitors"],
        known=["promo"],
    )
    assert fitted.categories == {"region": ("east", "west"), "class_id": (1, 2)}
    future = fitted.make_future_dataframe().assign(
        promo=1, known_at="2025-04-30"
    )
    result = fitted.predict(future=future.iloc[::-1])
    rows, targets, features = [], [], []
    for _, series in data.groupby("unique_id"):
        records = list(series.itertuples())
        for lead in leads:
            features.append(_example(records, -1, 1, lead))
            for index in range(1, len(records) - lead):
                origin = records[index + 1].ds
                target = records[index + lead]
                if (
                    max(row.available_at for row in records[: index + 1])
                    >= origin
                ):
                    continue
                if target.known_at >= origin:
                    continue
                rows.append(_example(records, index, target.promo, lead))
                targets.append(target.y)
    assert fitted.training_rows == (len(targets),)
    expected = linear_model.Ridge().fit(rows, targets).predict(features)
    np.testing.assert_allclose(result.prediction, expected)
    assert (result.origin == pd.Timestamp("2025-05-01")).all()
    np.testing.assert_array_equal(result.horizon, np.tile(leads, 4))
    np.testing.assert_array_equal(
        result.reference, np.repeat(data.groupby("unique_id").y.last(), 2)
    )
    by_lead = fitted.predict(3, future=future.iloc[::2])
    pd.testing.assert_frame_equal(
        by_lead, result.iloc[::2].reset_index(drop=True)
    )
    with pytest.raises(ValueError, match="known_at"):
        fitted.predict(future=future.assign(known_at=fitted.origin))


@pytest.mark.parametrize("freq", ["D", "h", "ME"])
def test_stacked_dense_matches_fitted_and_handles_earlier_cutoffs(freq):
    data = _sales((18, 18), freq)
    model = forecast.regression(strategy="stacked")
    fitted = forecast.fit_regression(data, model, freq=freq, horizon=4)
    result = fitted.predict()
    expected = forecast.predict(data, {"model": model}, horizon=4, freq=freq)
    np.testing.assert_allclose(
        result.prediction,
        expected.sort_values(["unique_id", "ds"]).prediction,
    )
    assert fitted.training_rows == (76,)
    pd.testing.assert_frame_equal(result, fitted.predict())


def test_lead_is_a_feature_and_inputs_stay_fixed():
    sales = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=20),
            "y": np.arange(20, dtype=float),
        }
    )
    estimator = linear_model.LinearRegression()
    model = forecast.regression(
        estimator,
        strategy="stacked",
        scale=False,
        calendar=False,
        lags=(1,),
        windows=(),
        ewm=(),
    )
    result = forecast.predict(sales, {"m": model}, horizon=5)
    np.testing.assert_allclose(result.prediction, np.arange(20, 25))
    assert not hasattr(estimator, "coef_")


def test_sparse_direct_matches_selected_dense_leads():
    data = _sales()
    model = _model("direct")
    dense = forecast.fit_regression(data, model, horizon=5).predict()
    sparse = forecast.fit_regression(data, model, horizon=np.array([2, 5]))
    expected = dense[dense.horizon.isin([2, 5])].reset_index(drop=True)
    pd.testing.assert_frame_equal(sparse.predict(), expected)
    assert sparse.training_rows == (25, 16)
    assert sparse.make_future_dataframe(3).ds.eq("2025-05-02").all()
    with pytest.raises(ValueError, match="No fitted leads"):
        sparse.predict(1)
    with pytest.raises(ValueError, match="exceeds"):
        sparse.predict(6)


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_static_category_updates_are_validated_before_advancing(strategy):
    data = _sales()
    fitted = forecast.fit_regression(
        data, _model(strategy), horizon=2, categorical=["region"]
    )
    before = fitted.predict()
    updates = fitted.make_future_dataframe(1).assign(
        y=[3, 4, 5, 6], region=["east", "west", "east", "west"]
    )
    with pytest.raises(ValueError, match="unknown category"):
        fitted.update(updates.assign(region="north"))
    with pytest.raises(ValueError, match="cannot change"):
        fitted.update(updates.assign(region="west"))
    pd.testing.assert_frame_equal(before, fitted.predict())
    fitted.update(updates)
    assert fitted.origin == pd.Timestamp("2025-05-02")
    np.testing.assert_array_equal(
        fitted.predict().reference, np.repeat(updates.y, 2)
    )


@pytest.mark.parametrize("category", [None, "  ", 1, "different", 2.5])
def test_reject_bad_categories(category):
    data = _sales()
    data["region"] = data.region.astype(object)
    data.loc[1, "region"] = category
    with pytest.raises(ValueError, match="categories|constant"):
        forecast.fit_regression(data, _model(), categorical=["region"])


def test_reject_invalid_column_names():
    data = _sales()
    with pytest.raises(ValueError, match="distinct categorical"):
        forecast.fit_regression(data, categorical=["town"])
    with pytest.raises(ValueError, match="distinct"):
        forecast.fit_regression(data, categorical=["area"], static=["area"])


@pytest.mark.parametrize(
    "horizon", [[], [0], [2, 1], [1, 1], [1.5], [True], np.array([[2]])]
)
def test_reject_ambiguous_or_invalid_leads(horizon):
    with pytest.raises(ValueError, match="lead"):
        forecast.fit_regression(_sales(), _model(), horizon=horizon)


def test_reject_recursive_sparse_and_untrainable_leads():
    with pytest.raises(ValueError, match="selected leads"):
        forecast.fit_regression(_sales(), horizon=[1, 2])
    with pytest.raises(ValueError, match="No training examples for lead 12"):
        forecast.fit_regression(_sales(), _model(), horizon=[1, 12])


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_delay_bridged_only_by_dense_runner(strategy):
    """Checks forecasts against a fit on the exact published prefix."""
    data = _sales((19, 19))[["ds", "unique_id", "y"]]
    data["available_at"] = data.ds + pd.offsets.Day(2)
    model = _model(strategy)
    late = data.available_at >= pd.Timestamp("2025-05-01")
    history = data.loc[~late].drop(columns="available_at")
    expected = forecast.fit_regression(history, model, horizon=5).predict()
    expected = expected.loc[expected.horizon > 2].reset_index(drop=True)
    for replacement in [0, 1e5]:
        data.loc[late, "y"] = replacement
        result = forecast.predict(data, {"m": model}, horizon=3)
        assert result.bridge.eq(2).all()
        result = result.sort_values(["unique_id", "ds"], ignore_index=True)
        pd.testing.assert_series_equal(result.ds, expected.ds)
        np.testing.assert_allclose(result.prediction, expected.prediction)
        with pytest.raises(ValueError, match="available_at"):
            forecast.fit_regression(data, model, horizon=3)


def test_reject_duplicate_columns_when_finding_missing_dates():
    model = forecast.fit_regression(_sales((18,)))
    future = model.make_future_dataframe()
    with pytest.raises(ValueError, match="distinct column"):
        model.get_missing_future(pd.concat([future, future], axis=1))


def test_overflow_during_target_scaling_does_not_modify_state():
    data = _sales((18,))
    model = forecast.fit_regression(data.assign(y=data.y * 0.01))
    before = model.predict()
    updates = model.make_future_dataframe().assign(y=np.finfo(float).max)
    with pytest.raises(ValueError, match="finite standardized observations"):
        model.update(updates)
    pd.testing.assert_frame_equal(before, model.predict())
    with pytest.raises(ValueError, match="finite standardized targets"):
        forecast.fit_regression(data.assign(y=data.y * 1e165))


def test_reject_overflow_when_converting_predictions_to_original_units():
    data = _sales((18,)).assign(y=np.arange(18.0))
    model = forecast.regression(
        dummy.DummyRegressor(strategy="constant", constant=np.finfo(float).max),
        strategy="stacked",
    )
    fitted = forecast.fit_regression(data, model)
    with pytest.raises(ValueError, match="Rescaled predictions"):
        fitted.predict()
