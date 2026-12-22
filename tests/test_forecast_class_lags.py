# SPDX-License-Identifier: SUL-1.0
"""Per-column lag selection for direct and conditional class probabilities."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast


def _history():
    dates = pd.date_range("2023-11-01", periods=80)
    rng = np.random.default_rng(8)
    return pd.DataFrame(
        {
            "ds": dates,
            "y": rng.integers(0, 2, len(dates)),
            "meter": rng.normal(size=len(dates)),
            "price": rng.uniform(size=len(dates)),
            "known_at": dates - pd.Timedelta(days=5),
            "available_at": dates + pd.Timedelta(days=1),
        }
    )


def _forest():
    return ensemble.RandomForestClassifier(n_estimators=23, random_state=1)


def _options():
    return dict(
        classes=(0, 1),
        horizon=2,
        lags=(1,),
        calendar=False,
        past=("meter",),
        known=("price",),
        past_lags={"meter": (2, 5)},
        known_lags={"price": (4,)},
    )


@pytest.mark.parametrize("target_plan", [False, True])
def test_manual_forest(target_plan):
    """Reconstruct design rows independently for a one-day release delay."""
    history = _history()
    # At historical origins, these prices were late even for the backward
    # offset. On the equality boundary the forecast still cannot use them.
    late = [9, 12, 17, 21, 23, 37, 51, 64]
    history.loc[late, "known_at"] = history.ds.loc[late] + pd.Timedelta(days=5)
    options = _options()
    if not target_plan:
        options["known_by_horizon"] = {1: (), 2: ()}
    model = forecast.fit_classification(
        history, chain=False, estimator=_forest(), **options
    )
    future = None
    if target_plan:
        future = model.make_future_dataframe().assign(
            price=[0.2, 0.8], known_at=history.ds.iat[0]
        )
    result = model.predict_proba(future=future)
    labels = history.y.to_numpy()
    meter = history.meter.to_numpy()
    price = history.price.to_numpy()
    for lead in (1, 2):
        # The location one day before each issue date is unreleased.
        rows = np.arange(6, len(history) - lead)
        available = history.known_at.to_numpy()
        times = history.ds.to_numpy()[rows]
        keep = available[rows - 5] < times
        if target_plan:
            keep &= available[rows + lead - 1] < times
        train = rows[keep]
        all_rows = np.append(train, len(history))
        fields = [
            np.eye(2)[labels[all_rows - 2]],
            np.ones(len(all_rows)),
        ]
        if target_plan:
            fields.append(
                np.append(price[train + lead - 1], future.price.iat[lead - 1])
            )
        design = np.column_stack(
            fields
            + [meter[all_rows - 3], meter[all_rows - 6], price[all_rows - 5]]
        )
        fitted = _forest().fit(design[:-1], labels[train + lead - 1])
        np.testing.assert_allclose(
            result.loc[result.horizon == lead, ["prob_0", "prob_1"]],
            fitted.predict_proba(design[-1:]),
        )


def test_classification_entry_points():
    """All direct workflows align rows, fitted features and release times."""
    first = _history().assign(unique_id="g")
    second = _history().assign(unique_id="g/1")
    second["meter"] *= -1
    second["price"] = 1 - second.price
    second["available_at"] += pd.Timedelta(days=1)
    data = pd.concat([first, second]).sample(frac=1, random_state=61)
    history = data[data.ds <= first.ds.iat[-3]]
    options = _options()
    run = forecast.run_classification(
        data.assign(y=data.y.where(data.ds <= first.ds.iat[-3])),
        models={"direct": _forest()},
        windows=2,
        **options,
    )
    backtest = forecast.backtest_class_paths(
        history, estimator=_forest(), chain=False, windows=2, **options
    )
    fitted = forecast.fit_classification(
        history, estimator=_forest(), chain=False, **options
    )
    future = data.loc[data.ds > first.ds.iat[-3]].drop(columns="y")
    live = fitted.predict_proba(future=future)
    for actual, expected in ((run.backtest, backtest), (run.future, live)):
        keys = ["origin", "ds", "unique_id"]
        cols = ["prob_0", "prob_1"]
        pd.testing.assert_frame_equal(
            actual.set_index(keys)[cols].sort_index(),
            expected.set_index(keys)[cols].sort_index(),
        )
        assert actual.bridge.eq(2).all()


def test_persisted_offsets(tmp_path):
    """Frozen covariates survive reload and repeated scenario simulation."""
    history = _history()
    model = forecast.fit_classification(history, **_options())
    future = model.make_future_dataframe().assign(
        price=[0.5, 0.1], known_at=history.ds.iat[0]
    )
    path = tmp_path / "chain.json"
    model.save(path)
    loaded = forecast.load_classification(path)
    pd.testing.assert_frame_equal(
        model.sample_paths(future=future, seed=12),
        loaded.sample_paths(future=future, seed=12),
    )


@pytest.mark.parametrize(
    ("name", "lags"),
    [
        ("past_lags", {"price": (1,)}),
        ("known_lags", {"meter": (1,)}),
        ("past_lags", {"meter": ()}),
        ("known_lags", {"price": (1, 1)}),
        ("past_lags", {"meter": (0,)}),
        ("known_lags", {"price": (-2,)}),
        ("past_lags", {"meter": (True,)}),
        ("known_lags", {"price": "1"}),
        ("past_lags", (2,)),
        ("known_lags", {"price": 2}),
    ],
)
def test_invalid_offsets(name, lags):
    options = _options()
    options[name] = lags
    with pytest.raises(ValueError, match=name):
        forecast.fit_classification(_history(), **options)


def test_insufficient_history():
    with pytest.raises(ValueError, match="Not enough history"):
        forecast.fit_classification(_history(), max_history=6, **_options())
