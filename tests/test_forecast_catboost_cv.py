# SPDX-License-Identifier: SUL-1.0
"""Checks staged CatBoost predictions against independent native fits."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.boosting_cv import fit_boosted_cv
from falak_ml.forecast.regression import regression


def _model(strategy):
    return regression(
        strategy=strategy,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


def _forecast(y, weights, iteration):
    """Fit exactly the requested number of trees, then roll forward by hand."""
    library = pytest.importorskip("catboost")
    booster = library.CatBoostRegressor(
        iterations=iteration,
        depth=6,
        learning_rate=0.05,
        random_seed=0,
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )
    booster.fit(y[:-1, None], y[1:], sample_weight=weights[1:])
    values = [y[-1]]
    for _ in range(3):
        values.extend(booster.predict([[values[-1]]], thread_count=1))
    return values[1:]


def test_catboost_prefixes_match_recursive_refits():
    """Expect every held-out path and the selected final refit to match."""
    pytest.importorskip("catboost")
    dates = pd.date_range("2024-01-01", periods=100)
    y = np.sin(np.arange(100, dtype=float) * 0.15)
    weights = 1 + np.arange(100) % 4
    run = fit_boosted_cv(
        pd.DataFrame({"ds": dates, "y": y, "weight": weights}),
        "catboost",
        model=_model("recursive"),
        windows=2,
        horizon=3,
        step=2,
        sample_weight="weight",
        rounds=7,
        min_delta=10,
        patience=2,
        keep_predictions=True,
    )
    assert run.history["iteration"].tolist() == [1, 2, 3]
    assert run.best_iteration == 1
    assert run.fitted.training_rows == (99,)
    assert len(run.stage_predictions) == 18
    for iteration in (1, 2, 3):
        losses = []
        for i in (95, 97):
            expected = _forecast(y[:i], weights[:i], iteration)
            rows = run.stage_predictions
            mask = (rows["origin"] == dates[i]) & (
                rows["iteration"] == iteration
            )
            np.testing.assert_allclose(rows.loc[mask, "prediction"], expected)
            losses.append(
                np.average(
                    np.abs(y[i : i + 3] - expected),
                    weights=weights[i : i + 3],
                )
            )
        assert run.history["validation_mae"][iteration - 1] == pytest.approx(
            np.mean(losses)
        )
    np.testing.assert_allclose(
        run.predict()["prediction"], _forecast(y, weights, 1)
    )


def _sales():
    rng = np.random.default_rng(12)
    dates = pd.date_range("2025-01-01", periods=130)
    sale = rng.integers(2, size=len(dates))
    active = rng.integers(2, size=len(dates))
    one = pd.DataFrame(
        {
            "ds": dates,
            "y": 10 * sale + 3 * np.roll(active, 2),
            "unique_id": "one",
            "available_at": dates + pd.Timedelta(1, "D"),
            "region": "west",
            "size": 5,
            "event": np.where(sale, "sale", "regular"),
            "status": np.where(active, "on", "off"),
            "price": 8,
            "temp": rng.normal(size=len(dates)),
            "known_at": dates[0],
            "weight": 1 + np.arange(len(dates)) % 4,
        }
    )
    two = one.assign(unique_id="two", size=8, region="east", y=one["y"] + 5)
    return pd.concat([one, two], ignore_index=True)


def _run(data, strategy):
    return fit_boosted_cv(
        data,
        "catboost",
        model=_model(strategy),
        windows=2,
        horizon=2,
        rounds=14,
        eval_every=7,
        depth=4,
        learning_rate=0.3,
        static=["size"],
        categorical=["region"],
        known=["price"],
        categorical_known=["event"],
        past=["temp"],
        categorical_past=["status"],
        sample_weight="weight",
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_all_roles_with_delayed_targets(strategy):
    pytest.importorskip("catboost")
    sales = _sales()
    run = _run(sales, strategy)
    assert run.bridge == 1
    assert run.folds["bridge"].eq(1).all()
    assert run.history["iteration"].tolist() == [7, 14]
    scored = run.validation_predictions
    assert scored["available_at"].lt(run.origin).all()
    assert len(scored) == 8
    dates = pd.date_range(sales["ds"].max(), periods=3)
    regular = pd.DataFrame(
        [(key, day) for key in ("one", "two") for day in dates],
        columns=["unique_id", "ds"],
    ).assign(event="regular", price=8, known_at=dates[0])
    baseline = run.predict(future=regular)
    assert baseline["horizon"].tolist() == [1, 2, 1, 2]
    assert baseline["ds"].min() == run.origin
    sale = run.predict(future=regular.assign(event="sale"))
    assert (sale["prediction"] - baseline["prediction"] > 5).all()

    # Both labels and status are released at the issue timestamp.
    sales.loc[sales["ds"] == dates[0], ["y", "status"]] = [-9999, "unseen"]
    other = _run(sales, strategy)
    pd.testing.assert_frame_equal(run.folds, other.folds)
    pd.testing.assert_frame_equal(baseline, other.predict(future=regular))
    with pytest.raises(ValueError, match="known_at"):
        run.predict(future=regular.assign(known_at=run.origin))
    with pytest.raises(ValueError, match="Unknown dynamic category"):
        run.predict(future=regular.assign(event="unknown"))


def test_first_window_rejects_category_only_available_in_later_folds():
    pytest.importorskip("catboost")
    sales = _sales()
    dates = sales["ds"].drop_duplicates()
    sales.loc[sales["ds"] == dates.iloc[-5], "event"] = "first_seen"
    with pytest.raises(ValueError, match="positive-weight training"):
        _run(sales, "stacked")
