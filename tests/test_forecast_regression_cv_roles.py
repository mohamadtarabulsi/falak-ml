# SPDX-License-Identifier: SUL-1.0
"""Checks rolling target transforms against fitting and updating by hand."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler

from falak_ml import forecast


def _panel(delay=0):
    """Two stores in unsorted order with non-unique row indices."""
    dates = pd.date_range("2024-03-01", periods=40)
    random = np.random.default_rng(314)
    stores = []
    for key, label in ((2, "west"), (1, "east")):
        price = random.uniform(1, 6, len(dates))
        stores.append(
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": dates,
                    "available_at": dates.shift(delay),
                    "known_at": dates.shift(-7),
                    "price": price,
                    "promo": random.uniform(size=len(dates)),
                    "size": key * 10,
                    "region": label,
                    "returns": random.uniform(size=len(dates)),
                    "cost": random.uniform(size=len(dates)),
                    "y": 5 * key + price + random.normal(size=len(dates)),
                }
            )
        )
    return pd.concat(stores).sample(frac=1, random_state=12)


def _model(strategy="direct", differences=(1,)):
    return forecast.transform(
        forecast.regression(
            strategy=strategy,
            lags=(1, 3),
            windows=(),
            ewm=(),
            calendar=False,
        ),
        global_transformer=StandardScaler(),
        differences=differences,
        scale=True,
    )


def _options():
    return dict(
        horizon=2,
        known=["price", "promo"],
        known_by_horizon={1: ["price"], 2: []},
        static=["size"],
        categorical=["region"],
        past=["returns"],
        sample_weight="cost",
        keep_last_n=4,
        fitted=True,
    )


@pytest.mark.parametrize("interval", [True, False, 2])
@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_all_roles_match_manual_fit_and_update(interval, strategy):
    """Matches forecasts and diagnostics with transformed target feedback."""
    data = _panel()
    options = _options()
    model = _model(strategy)
    hooks = dict(
        before_predict=lambda x: x * 0.8,
        after_predict=lambda s: s + 1,
    )
    result = forecast.regression_backtest(
        data,
        {"m": model},
        windows=3,
        step=1,
        refit=interval,
        **options,
        **hooks,
    )
    state = None
    expected = []
    for index, (origin, frame) in enumerate(
        result.predictions.groupby("origin")
    ):
        history = data[data.ds < origin]
        if state is None or (interval and index % interval == 0):
            state = forecast.fit_regression(history, model, **options)
            expected.append(
                state.fitted_values().assign(model="m", fold_origin=origin)
            )
        else:
            state.update(history[history.ds >= state.origin])
        future = data[data.ds.isin(frame.ds)][
            ["unique_id", "ds", "price", "promo", "known_at"]
        ]
        predicted = state.predict(future=future, **hooks)
        np.testing.assert_allclose(
            frame.sort_values(["unique_id", "ds"]).prediction,
            predicted.prediction,
        )
    pd.testing.assert_frame_equal(
        result.fitted, pd.concat(expected, ignore_index=True)
    )


@pytest.mark.parametrize("interval", [True, False])
def test_delayed_targets_and_features_stay_hidden(interval):
    data = _panel(delay=2)
    settings = dict(
        models={"m": _model()}, windows=3, step=1, refit=interval, **_options()
    )
    result = forecast.regression_backtest(data, **settings)
    first = result.predictions.origin.min()
    changed = data.copy()
    hidden = changed.available_at >= first
    changed.loc[hidden, ["y", "returns", "cost"]] *= 8
    revised = forecast.regression_backtest(changed, **settings)
    at_first = result.predictions.origin == first
    np.testing.assert_array_equal(
        revised.predictions.prediction[at_first],
        result.predictions.prediction[at_first],
    )
    assert not np.allclose(
        revised.predictions.prediction[~at_first],
        result.predictions.prediction[~at_first],
    )
    # Unreleased properties must never enter the vocabulary or weights.
    hidden = data.available_at >= result.predictions.origin.max()
    data.loc[hidden, "region"] = "unknown"
    data.loc[hidden, "size"] = -1
    data.loc[hidden, ["cost", "returns"]] = np.nan
    untouched = forecast.regression_backtest(data, **settings)
    pd.testing.assert_frame_equal(result.fitted, untouched.fitted)
    pd.testing.assert_frame_equal(result.predictions, untouched.predictions)


def test_transformed_recursive_feedback_and_plain_model():
    """Constant zero differences carry each adjusted prediction forward."""
    data = _panel()
    base = forecast.regression(
        DummyRegressor(strategy="constant", constant=0.0),
        lags=(1,),
        windows=(),
        ewm=(),
        scale=False,
    )
    models = {"plain": base, "diff": forecast.transform(base, differences=1)}
    result = forecast.regression_backtest(
        data,
        models,
        horizon=3,
        windows=3,
        refit=False,
        after_predict=lambda s: s + 2,
        keep_last_n=1,
        fitted=False,
    )
    assert result.fitted.empty
    rows = result.predictions
    np.testing.assert_allclose(rows[rows.model == "plain"].prediction, 2)
    diff = rows[rows.model == "diff"]
    np.testing.assert_allclose(
        diff.prediction, diff.reference + 2 * diff.horizon
    )


@pytest.mark.parametrize("interval", [True, False])
def test_static_changes_between_disjoint_windows_raise(interval):
    data = _panel()
    data.loc[data.ds >= data.ds.max() - pd.Timedelta(11, "D"), "size"] = 4
    with pytest.raises(ValueError, match="between folds"):
        forecast.regression_backtest(
            data,
            {"m": _model()},
            windows=2,
            step=10,
            max_history=10,
            refit=interval,
            **_options(),
        )


def test_shifted_stacked_forecasts_with_frozen_transforms():
    data = _panel()
    model = _model("stacked", differences=())
    options = _options()
    options.update(output_chunk_shift=2, known_by_horizon={3: [], 4: ["promo"]})
    result = forecast.regression_backtest(
        data, {"m": model}, windows=3, step=2, refit=False, **options
    )
    state = None
    for origin, rows in result.predictions.groupby("origin"):
        history = data[data.ds < origin]
        if state is None:
            state = forecast.fit_regression(history, model, **options)
        else:
            state.update(history[history.ds >= state.origin])
        future = data[data.ds.isin(rows.ds)][
            ["unique_id", "ds", "price", "promo", "known_at"]
        ]
        expected = state.predict(future=future)
        assert set(expected.ds) == set(rows.ds)
        np.testing.assert_allclose(
            rows.sort_values(["unique_id", "ds"]).prediction,
            expected.prediction,
        )


def test_delayed_known_columns_follow_scored_leads_only():
    data = _panel(delay=2)
    origin = data.ds.max() - pd.Timedelta(1, "D")
    data.loc[data.ds > origin, "known_at"] = origin
    result = forecast.regression_backtest(
        data, {"m": _model()}, windows=1, **_options()
    )
    assert set(result.predictions.origin) == {origin}
    data.loc[data.ds == origin, "known_at"] = origin
    with pytest.raises(ValueError, match="strictly before origin"):
        forecast.regression_backtest(
            data, {"m": _model()}, windows=1, **_options()
        )


@pytest.mark.parametrize(
    ("strategy", "settings", "message"),
    [
        ("direct", {"past": ["price"]}, "distinct"),
        ("stacked", {"static": ["size", "size"]}, "distinct"),
        ("direct", {"past": ["absent"]}, "Missing columns"),
        ("direct", {"categorical": ["absent"]}, "categorical"),
        ("direct", {"sample_weight": "returns"}, "separate weight"),
        (
            "direct",
            {"output_chunk_shift": 1, "known_by_horizon": None},
            "consecutive leads",
        ),
        ("recursive", {"known_by_horizon": None}, "multistep past"),
    ],
)
def test_incompatible_features_and_models_raise(strategy, settings, message):
    with pytest.raises(ValueError, match=message):
        forecast.regression_backtest(
            _panel(),
            {"m": _model(strategy)},
            windows=1,
            **(_options() | settings),
        )
