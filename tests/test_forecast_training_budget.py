# SPDX-License-Identifier: SUL-1.0
"""Checks reproducible selection of released training rows per estimator."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast


def _panel():
    """Creates four series with unequal histories and one released weight."""
    frames = []
    for index, count in enumerate((45, 38, 45, 50)):
        dates = pd.date_range(end="2025-03-01", periods=count)
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"s{index}",
                    "ds": dates,
                    "y": np.arange(count, dtype=float) ** 2 + index,
                    "weight": np.arange(count, dtype=float) % 4,
                    "available_at": dates,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _model(strategy):
    return forecast.regression(
        strategy=strategy,
        lags=(1, 3),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


@pytest.mark.parametrize(
    ("strategy", "counts"),
    [("stacked", (18,)), ("direct", (18, 18, 18)), ("recursive", (18,))],
)
def test_training_limits_match_independent_weighted_fits(strategy, counts):
    frame = _panel()
    frame.loc[11, "available_at"] = frame.loc[14, "ds"]
    options = dict(
        horizon=3,
        training_budget=forecast.TrainingBudget(2, 18, seed=233),
        sample_weight="weight",
    )
    model = _model(strategy)
    prepared = forecast.preprocess_regression(frame, model, **options)
    table = prepared.to_frame()
    pd.testing.assert_frame_equal(
        table,
        forecast.preprocess_regression(
            frame.iloc[::-1], model, **options
        ).to_frame(),
    )
    full = forecast.preprocess_regression(
        frame, model, horizon=3, sample_weight="weight"
    ).to_frame()
    assert len(table.merge(full)) == len(table)
    assert len(table.drop_duplicates()) == len(table)
    assert table.unique_id.nunique() <= 2
    fitted = prepared.fit(linear_model.Ridge(), fitted=True)
    assert fitted.training_rows == counts
    actual = fitted.fitted_values()
    pd.testing.assert_frame_equal(actual.iloc[:, :5], table.iloc[:, :5])
    groups = (
        table.groupby("horizon") if strategy == "direct" else [(None, table)]
    )
    for _, rows in groups:
        features = rows[list(prepared.feature_names)]
        estimator = linear_model.Ridge().fit(
            features, rows.target, sample_weight=rows.sample_weight
        )
        np.testing.assert_allclose(
            actual.loc[rows.index, "prediction"],
            estimator.predict(features),
            atol=1e-8,
        )
    state = forecast.fit_regression(frame, model, fitted=True, **options)
    assert state.training_rows == counts
    predictions = state.predict()
    assert len(predictions) == 12
    assert set(predictions.unique_id) == set(frame.unique_id)


def test_budget_per_refit_and_recursive_diagnostics():
    panel = _panel()
    model = _model("recursive")
    budget = forecast.TrainingBudget(max_num_items=2, max_num_samples=10)
    run = forecast.regression_backtest(
        panel,
        {"m": model},
        horizon=3,
        windows=3,
        training_budget=budget,
    )
    assert len(run.predictions) == 36
    assert (run.fitted.groupby("fold_origin").size() == 10).all()
    state = forecast.fit_regression(
        panel, model, horizon=3, training_budget=budget, fitted=3
    )
    values = state.fitted_values()
    assert (values.horizon == 1).sum() == 10
    assert values.horizon.max() == 3
    assert values.unique_id.nunique() == 2


def test_backtest_keeps_the_limit_a_model_brings_along():
    limit = forecast.TrainingBudget(max_num_items=2, max_num_samples=10)
    options = dict(lags=(1, 2), windows=(), ewm=(), calendar=False)
    own = forecast.regression(training_budget=limit, **options)
    plain = forecast.regression(**options)
    run = dict(horizon=3, windows=2, fitted=True)
    kept = forecast.regression_backtest(_panel(), {"m": own}, **run)
    given = forecast.regression_backtest(
        _panel(), {"m": plain}, training_budget=limit, **run
    )
    pd.testing.assert_frame_equal(kept.predictions, given.predictions)
    assert kept.fitted.groupby(["fold_origin", "horizon"]).size().eq(10).all()
    # A limit for the whole backtest still goes before the model's own.
    wider = forecast.TrainingBudget(max_num_samples=20)
    replaced = forecast.regression_backtest(
        _panel(), {"m": own}, training_budget=wider, **run
    )
    counts = replaced.fitted.groupby(["fold_origin", "horizon"]).size()
    assert counts.eq(20).all()


def test_stacked_positive_samples_survive_a_tight_cap():
    panel = _panel()
    panel["weight"] = (panel.index == 5).astype(float)
    model = _model("stacked")
    options = dict(horizon=3, sample_weight="weight")
    for seed in range(3):
        budget = forecast.TrainingBudget(1, 3, seed=seed)
        table = forecast.preprocess_regression(
            panel, model, training_budget=budget, **options
        ).to_frame()
        assert len(table) == 3
        assert table.horizon.tolist() == [1, 2, 3]
        assert table.sample_weight.eq(1).all()
    with pytest.raises(ValueError, match="max_num_samples"):
        forecast.fit_regression(
            panel,
            model,
            training_budget=forecast.TrainingBudget(1, 2),
            **options,
        )
    with pytest.raises(ValueError, match="positive"):
        forecast.fit_regression(
            panel.assign(weight=0),
            model,
            training_budget=forecast.TrainingBudget(max_num_samples=10),
            **options,
        )


def test_long_lead_forces_series_with_enough_history():
    panel = _panel()
    for seed in range(8):
        state = forecast.fit_regression(
            panel,
            _model("stacked"),
            horizon=[1, 46],
            fitted=True,
            training_budget=forecast.TrainingBudget(1, 4, seed=seed),
        )
        assert state.training_rows == (4,)
        assert set(state.fitted_values().unique_id) == {"s3"}


@pytest.mark.parametrize("invalid", [-1, True, 1.5, np.timedelta64(1, "D")])
def test_invalid_limits(invalid):
    with pytest.raises(ValueError, match="max_num_items"):
        forecast.TrainingBudget(max_num_items=invalid)
    with pytest.raises(ValueError, match="max_num_samples"):
        forecast.TrainingBudget(max_num_samples=invalid)
    with pytest.raises(ValueError, match="seed"):
        forecast.TrainingBudget(seed=invalid)


def test_draw_covers_the_whole_history():
    """Each quarter of a long history gives about a quarter of the rows."""
    size = 4000
    panel = pd.DataFrame(
        {
            "unique_id": "s",
            "ds": pd.date_range("2015-01-01", periods=size),
            "y": np.arange(size, dtype=float),
        }
    )
    budget = forecast.TrainingBudget(max_num_samples=400, seed=5)
    prepared = forecast.preprocess_regression(
        panel, _model("recursive"), horizon=1, training_budget=budget
    )
    quarters = prepared.to_frame()["target"] // (size / 4)
    counts = quarters.value_counts().sort_index()
    assert counts.sum() == 400
    # About four standard deviations of a count with mean 100.
    np.testing.assert_allclose(counts, 100, atol=35)


def test_inactive_budget_preserves_all_rows_and_design():
    data = _panel()
    model = _model("stacked")
    baseline = forecast.preprocess_regression(data, model, horizon=4)
    inactive = forecast.preprocess_regression(
        data,
        model,
        horizon=4,
        training_budget=forecast.TrainingBudget(20, 2000),
    )
    pd.testing.assert_frame_equal(baseline.to_frame(), inactive.to_frame())
    with pytest.raises(TypeError, match="TrainingBudget"):
        forecast.fit_regression(data, model, horizon=3, training_budget=4)
