# SPDX-License-Identifier: SUL-1.0
"""Check pooled lag regressions against independently assembled examples."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast


def _panel(lengths=(19, 9, 23, 19), end="2025-01-31"):
    """Generate unequal series with different means and a common end."""
    random = np.random.default_rng(73)
    parts = [
        pd.DataFrame(
            {
                "unique_id": key,
                "ds": pd.date_range(end=end, periods=count),
                "y": random.normal(key * 2.0, 1.5, count),
            }
        )
        for key, count in enumerate(lengths)
    ]
    return pd.concat(parts, ignore_index=True)


def _features(prefix):
    """Recompute every transform from scratch for a single origin."""
    values = np.asarray(prefix)
    result = [values[-1], values[-4]]
    for window in [values[-5:-1], values[[-9, -6]], values[:-1]]:
        result.extend(
            [
                window.max(),
                window.std(ddof=1),
                window.sum(),
                window.min(),
                window.mean(),
            ]
        )
    smooth = values[0]
    for item in values[1:-1]:
        smooth = 0.35 * item + 0.65 * smooth
    return result + [smooth]


def _model(strategy="recursive"):
    return forecast.lag_regression(
        linear_model.Ridge(),
        lags=(1, 4),
        rolling=(4,),
        seasonal=((3, 2),),
        expanding=True,
        ewm=0.35,
        offset=2,
        statistics=("max", "std", "sum", "min", "mean"),
        calendar=False,
        strategy=strategy,
    )


def _manual_fit(history, leads=(1,), stacked=False):
    """Fit a reference model with all complete examples at the given leads."""
    rows, targets = [], []
    for lead in leads:
        for _, series in history.groupby("unique_id"):
            values = series["y"].to_numpy()
            for origin in range(9, len(values) - lead + 1):
                row = _features(values[:origin])
                rows.append(row + [lead] if stacked else row)
                targets.append(values[origin + lead - 1])
    return linear_model.Ridge().fit(rows, targets)


def _manual_recursive(model, history, horizon):
    """Append predictions one at a time, rebuilding the entire prefix."""
    predictions = []
    for _, series in history.groupby("unique_id"):
        values = list(series["y"])
        for _ in range(horizon):
            item = model.predict([_features(values)])[0]
            values.append(item)
            predictions.append(item)
    return predictions


def test_recursive_training_updates_and_subset():
    data = _panel()
    fitted = forecast.fit_regression(data.iloc[::-1], _model())
    assert fitted.training_rows == (34,)
    manual = _manual_fit(data)
    expected = _manual_recursive(manual, data, 8)
    before = fitted.predict(8)
    np.testing.assert_allclose(before["prediction"], expected)
    pd.testing.assert_frame_equal(before, fitted.predict(8))

    updates = _panel((4, 4, 4, 4), "2025-02-04")
    selected = fitted.subset([2, 0])
    selected.update(updates[updates.unique_id.isin([0, 2])])
    pd.testing.assert_frame_equal(before, fitted.predict(8))
    for _, new in updates.groupby("ds"):
        fitted.update(new)
    combined = pd.concat([data, updates])
    expected = _manual_recursive(manual, combined, 8)
    result = fitted.predict(8)
    np.testing.assert_allclose(result["prediction"], expected)
    np.testing.assert_allclose(
        selected.predict(8)["prediction"],
        result[result.unique_id.isin(["0", "2"])]["prediction"],
    )


def test_transfer_resets_prefix_moments_for_new_ids():
    data = _panel()
    fitted = forecast.fit_regression(data, _model())
    other = _panel((13, 26, 10))
    other["unique_id"] += 10
    other["y"] = 3.0 - other["y"]
    expected = _manual_recursive(_manual_fit(data), other, 6)
    np.testing.assert_allclose(
        fitted.transfer(other).predict(6)["prediction"], expected
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_sparse_leads_share_fixed_origin(strategy):
    data = _panel()
    leads = (1, 7)
    fitted = forecast.fit_regression(data, _model(strategy), horizon=leads)
    rows = [_features(g["y"]) for _, g in data.groupby("unique_id")]
    if strategy == "stacked":
        assert fitted.training_rows == (50,)
        manual = _manual_fit(data, leads, stacked=True)
        predictions = [
            manual.predict([row + [lead] for row in rows]) for lead in leads
        ]
    else:
        assert fitted.training_rows == (34, 16)
        predictions = [
            _manual_fit(data, (lead,)).predict(rows) for lead in leads
        ]
    np.testing.assert_allclose(
        fitted.predict()["prediction"], np.column_stack(predictions).ravel()
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_aligned_runner_and_pooled_fit_agree(strategy):
    data = _panel((26, 26))
    model = _model(strategy)
    fitted = forecast.fit_regression(data, model, horizon=4)
    result = forecast.predict(data, {"test": model}, horizon=4)
    np.testing.assert_allclose(
        result.sort_values(["unique_id", "ds"])["prediction"],
        fitted.predict()["prediction"],
    )


@pytest.mark.parametrize(
    ("options", "width"),
    [
        ({"expanding": True, "statistics": ("std",), "offset": 3}, 4),
        ({"expanding": True}, 1),
        ({"expanding": True, "statistics": ("max", "sum")}, 1),
        ({"ewm": 0.1, "offset": 2}, 2),
        ({"rolling": (5,), "quantiles": (0.15, 0.6)}, 5),
        ({"seasonal": ((2, 3),), "offset": 2, "quantiles": (0.6,)}, 8),
    ],
)
def test_recursive_matches_recomputed_lag_table(options, width):
    data = _panel((16,))
    model = forecast.lag_regression(
        linear_model.Ridge(), lags=(), calendar=False, **options
    )
    fitted = forecast.fit_regression(data, model)
    assert fitted.training_rows == (len(data) - width,)
    result = fitted.predict(5)
    features = forecast.lag_features(data, lags=(), **options)
    assert tuple(features.columns[2:]) == model.spec.names
    manual = linear_model.Ridge().fit(
        features.iloc[width:-1, 2:].to_numpy(), data["y"].iloc[width:]
    )
    for row in result.itertuples():
        frame = forecast.lag_features(data, lags=(), origin=row.ds, **options)
        prediction = manual.predict(frame.iloc[-1:, 2:].to_numpy())[0]
        assert row.prediction == pytest.approx(prediction)
        data.loc[len(data)] = [0, row.ds, prediction]


def test_training_origin_boundaries_for_late_inputs():
    data = _panel((17,))
    dates = data["ds"]
    data["promo"] = np.arange(len(data), dtype=float)
    data["known_at"] = pd.Timestamp("2024-01-01")
    data["available_at"] = dates
    # Lead 3 permits origins 9..14. A delayed prefix blocks 9 and 10.
    data.loc[3, "available_at"] = dates[10]
    # A future feature arriving exactly at origin 13 blocks that example.
    data.loc[15, "known_at"] = dates[13]
    fitted = forecast.fit_regression(
        data, _model("direct"), horizon=[3], known=["promo"]
    )
    assert fitted.training_rows == (3,)
    values = data["y"].to_numpy()
    indices = [11, 12, 14]
    manual = linear_model.Ridge().fit(
        [_features(values[:i]) + [i + 2] for i in indices],
        values[np.array(indices) + 2],
    )
    future = fitted.make_future_dataframe().assign(
        promo=19.0, known_at="2024-01-01"
    )
    result = fitted.predict(future=future)
    np.testing.assert_allclose(
        result["prediction"], manual.predict([_features(values) + [19]])
    )


def test_complete_window_required_and_no_lead_wraparound():
    with pytest.raises(ValueError, match="at least 9"):
        forecast.fit_regression(_panel((16, 8)), _model())
    with pytest.raises(ValueError, match="No training examples for lead 4"):
        forecast.fit_regression(
            _panel((12, 9)), _model("direct"), horizon=(1, 4)
        )
    with pytest.raises(ValueError, match="fixed windows"):
        forecast.lag_regression(expanding=True, quantiles=(0.5,))


def test_overflow_during_update_leaves_state_unchanged():
    data = _panel((12,))
    model = forecast.lag_regression(
        lags=(), expanding=True, statistics=("std",)
    )
    fitted = forecast.fit_regression(data, model)
    expected = fitted.predict(2)
    with pytest.raises(ValueError, match="Nonfinite lag feature"):
        fitted.update(fitted.make_future_dataframe(1).assign(y=1e270))
    pd.testing.assert_frame_equal(fitted.predict(2), expected)
