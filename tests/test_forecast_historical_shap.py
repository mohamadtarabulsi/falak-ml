# SPDX-License-Identifier: SUL-1.0
"""Checks held-out explanations against independent rolling forecasts."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from falak_ml.forecast.fitted import preprocess_regression
from falak_ml.forecast.historical_shap import (
    historical_shap_values,
    plot_shap_summary,
)
from falak_ml.forecast.regression import regression
from falak_ml.forecast.shap_values import shap_values


def _panel(strategy="direct", horizon=4, *, known=False, past=False):
    days = np.arange(38)
    table = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=len(days)),
            "kind": "red",
            "y": np.sin(days) + 2 * days,
            "staff": days // 3,
            "price": 1 + days % 4,
            "known_at": pd.Timestamp("2024-01-01"),
        }
    )
    table = pd.concat(
        [table, table.assign(unique_id="b", y=table.y * 5 + 3, kind="blue")]
    )
    train = table[table.ds < "2025-01-31"]
    test = table[table.ds >= "2025-01-31"].sample(frac=1, random_state=0)
    model = regression(strategy=strategy, lags=(1, 2), calendar=False)
    design = preprocess_regression(
        train,
        model,
        horizon=horizon,
        categorical=["kind"],
        known=["price"] if known else (),
        past=["staff"] if past else (),
    )
    return design.fit(), design, test.reset_index(drop=True)


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_matches_frozen_predictions(strategy):
    fitted, design, test = _panel(strategy, known=True)
    original = fitted.predict(
        2, future=test[test.ds < "2025-02-02"].drop(columns="y")
    )
    values = historical_shap_values(
        fitted, design, test, 2, windows=4, step=2, max_background=7
    )
    pd.testing.assert_frame_equal(
        original,
        fitted.predict(
            2, future=test[test.ds < "2025-02-02"].drop(columns="y")
        ),
    )
    assert set(values[values.feature == "category_kind"].value) == {
        "red",
        "blue",
    }
    assert (values.n_background == 7).all()
    assert (
        values.actual
        == values.merge(test, on=["unique_id", "ds"], validate="many_to_one").y
    ).all()
    for date, actual in values.groupby("origin"):
        assert date == fitted.origin
        rows = test[test.ds.between(date, date + pd.Timedelta(days=1))]
        expected = shap_values(
            fitted, design, 2, future=rows.drop(columns="y"), max_background=7
        )
        pd.testing.assert_frame_equal(
            actual[expected.columns].reset_index(drop=True), expected
        )
        fitted.update(rows)


def test_exact_linear_contribution():
    y = np.arange(24, dtype=float)
    frame = pd.DataFrame(
        {"unique_id": "a", "ds": pd.date_range("2024", periods=24), "y": y}
    )
    model = regression(
        lags=(1,), windows=(), ewm=(), calendar=False, scale=False
    )
    design = preprocess_regression(frame.iloc[:20], model)
    fitted = design.fit(LinearRegression())
    result = historical_shap_values(
        fitted, design, frame.iloc[20:], 2, windows=3
    )
    np.testing.assert_allclose(result.value, [19, 20, 20, 21, 21, 22])
    np.testing.assert_allclose(result.prediction, result.actual)
    np.testing.assert_allclose(result.base_value, 10)
    np.testing.assert_allclose(result.contribution, result.actual - 10)


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_release_bridge(strategy):
    fitted, design, test = _panel(
        strategy, known=True, past=strategy != "recursive"
    )
    issue = pd.Timestamp("2025-02-06")
    test["available_at"] = test.ds
    delay = (test.ds == "2025-02-04") & (test.unique_id == "b")
    test.loc[delay, "available_at"] = issue
    # A price published inside the delayed period is known by the issue date.
    test.loc[test.ds >= issue, "known_at"] = issue - pd.Timedelta(hours=1)
    result = historical_shap_values(fitted, design, test, 2, windows=1)
    assert set(result.model_horizon) == {3, 4}
    assert set(result.horizon) == {1, 2}
    assert set(result.origin) == {issue}
    edited = test.copy()
    edited.loc[test.ds >= "2025-02-04", ["y", "staff"]] = 99999
    repeated = historical_shap_values(fitted, design, edited, 2, windows=1)
    pd.testing.assert_frame_equal(
        result.drop(columns="actual"), repeated.drop(columns="actual")
    )
    fitted.update(test[test.ds < "2025-02-04"])
    expected = fitted.predict(
        4,
        future=test[test.ds >= "2025-02-04"]
        .drop(columns="y")
        .assign(known_at="2024-01-01"),
    )
    np.testing.assert_allclose(
        result.drop_duplicates(["unique_id", "ds"]).prediction,
        expected[expected.horizon >= 3].prediction,
    )
    test.loc[test.ds == issue, "known_at"] = issue
    with pytest.raises(ValueError, match="known_at"):
        historical_shap_values(
            dataclasses.replace(fitted),
            design,
            test[test.ds >= "2025-02-04"],
            2,
            windows=1,
        )


def test_sparse_leads_and_inadequate_bridges():
    fitted, design, test = _panel(horizon=[1, 3, 5])
    result = historical_shap_values(fitted, design, test, 3)
    assert set(result.horizon) == {1, 3}
    test["available_at"] = test.ds + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="Missing fitted leads"):
        historical_shap_values(fitted, design, test, 3)
    with pytest.raises(ValueError, match="exceeds"):
        historical_shap_values(fitted, design, test, 5)


def test_bad_holdout():
    fitted, design, test = _panel()
    with pytest.raises(ValueError, match="every fitted ID"):
        historical_shap_values(fitted, design, test[test.unique_id == "a"])
    with pytest.raises(ValueError, match="static features"):
        historical_shap_values(fitted, design, test.assign(kind="unknown"))
    with pytest.raises(ValueError, match="Insufficient"):
        historical_shap_values(fitted, design, test, windows=6)


def test_plot_signed_summary():
    pytest.importorskip("matplotlib")
    fitted, design, test = _panel()
    result = historical_shap_values(fitted, design, test)
    figure = plot_shap_summary(result, horizon=1)
    axis = figure.axes[0]
    assert len(axis.collections) == result.feature.nunique()
    for label, points in zip(axis.get_yticklabels(), axis.collections):
        selected = result[
            (result.feature == label.get_text()) & (result.horizon == 1)
        ]
        np.testing.assert_allclose(
            points.get_offsets()[:, 0], selected.contribution
        )
    figure.canvas.draw()
    with pytest.raises(ValueError, match="input value"):
        plot_shap_summary(result.drop(columns="value"))
    with pytest.raises(ValueError, match="No forecasts"):
        plot_shap_summary(result, horizon=42)
    with pytest.raises(ValueError, match="finite numeric"):
        plot_shap_summary(result.assign(value=np.inf))
