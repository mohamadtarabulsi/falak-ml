# SPDX-License-Identifier: SUL-1.0
"""Verifies rolling booster selection, strict releases and final refitting."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.boosting_cv import fit_boosted_cv
from falak_ml.forecast.regression import regression


def _data(n=100):
    return pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=n),
            "y": np.arange(n, dtype=float),
        }
    )


def _model(**kwargs):
    return regression(
        lags=(1,), windows=(), ewm=(), calendar=False, scale=False, **kwargs
    )


def _reference(engine, y, iteration, horizon):
    """Fits an independent one-lag model to one chronological prefix."""
    library = pytest.importorskip(engine)
    features = pd.DataFrame({"x0": y[:-1]})
    options = {"max_depth": 6, "learning_rate": 0.05, "seed": 0}
    if engine == "lightgbm":
        options.update(
            objective="regression",
            num_leaves=31,
            min_data_in_leaf=2,
            num_threads=1,
            verbosity=-1,
        )
        train = library.Dataset(features, label=y[1:])
    else:
        options.update(
            objective="reg:squarederror", tree_method="hist", nthread=1
        )
        train = library.DMatrix(features, label=y[1:], nthread=1)
    fitted = library.train(options, train, num_boost_round=iteration)

    values = [y[-1]]
    for _ in range(horizon):
        frame = pd.DataFrame({"x0": [values[-1]]})
        if engine == "lightgbm":
            values.extend(fitted.predict(frame, num_threads=1))
        else:
            values.extend(fitted.predict(library.DMatrix(frame, nthread=1)))
    return values[1:]


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost"])
def test_matches_independent_recursive_refits(engine):
    """Checks each staged fold and the fresh fit on all released rows."""
    pytest.importorskip(engine)
    data = _data()
    y = data["y"].to_numpy()
    run = fit_boosted_cv(
        data, engine, model=_model(), windows=2, horizon=3, step=2, rounds=3
    )
    assert run.best_iteration == 3
    assert run.fitted.training_rows == (99,)
    assert len(run.folds) == 6
    for iteration in (1, 2, 3):
        losses = []
        for i in (95, 97):
            expected = _reference(engine, y[:i], iteration, 3)
            losses.append(np.mean(np.abs(y[i : i + 3] - expected)))
            if run.best_iteration == iteration:
                rows = run.validation_predictions
                rows = rows[rows["origin"] == data["ds"][i]]
                np.testing.assert_allclose(rows["prediction"], expected)
        fold = run.folds[run.folds["iteration"] == iteration]
        np.testing.assert_allclose(fold["validation_mae"], losses)
        assert run.history["validation_mae"][iteration - 1] == pytest.approx(
            np.mean(losses)
        )
    expected = _reference(engine, y, run.best_iteration, 3)
    np.testing.assert_allclose(run.predict()["prediction"], expected)


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost"])
def test_patience_stops_together_and_retrains_at_best(engine):
    pytest.importorskip(engine)
    data = _data()
    data.loc[90:, "y"] = 0
    run = fit_boosted_cv(
        data,
        engine,
        model=_model(),
        windows=2,
        horizon=5,
        rounds=12,
        patience=2,
    )
    assert run.best_iteration == 1
    assert run.history["iteration"].tolist() == [1, 2, 3]
    assert run.folds.groupby("origin").size().tolist() == [3, 3]
    np.testing.assert_allclose(
        run.predict()["prediction"],
        _reference(engine, data["y"].to_numpy(), 1, 5),
    )


def test_delays_for_selection_and_final_forecast():
    pytest.importorskip("lightgbm")
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(days=2)
    options = dict(windows=2, horizon=3, model=_model(), rounds=3)
    run = fit_boosted_cv(data, **options)
    assert (run.folds["bridge"] == 2).all()
    assert (
        (run.folds["origin"] - run.folds["train_end"])
        .eq(pd.Timedelta(days=3))
        .all()
    )
    scored = run.validation_predictions
    assert (scored["available_at"] < run.origin).all()
    assert scored["horizon"].tolist() == [1, 2, 3, 1, 2, 3]
    assert scored["reference"].tolist() == [89, 89, 89, 92, 92, 92]
    expected = _reference(
        "lightgbm", data["y"].to_numpy()[:-2], run.best_iteration, 5
    )
    prediction = run.predict()
    np.testing.assert_allclose(prediction["prediction"], expected[2:])
    assert prediction["horizon"].tolist() == [1, 2, 3]
    assert prediction["ds"].min() == run.origin
    assert prediction["bridge"].eq(2).all()

    # Change labels released at the exact issue timestamp and later.
    data.loc[98:, "y"] = -1e9
    other = fit_boosted_cv(data, **options)
    pd.testing.assert_frame_equal(run.folds, other.folds)
    pd.testing.assert_frame_equal(run.predict(), other.predict())


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost"])
@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_weighted_panel_in_original_units(engine, strategy):
    pytest.importorskip(engine)
    first = _data(55).assign(unique_id="a", region="east", size=5)
    second = first.assign(
        unique_id="b", region="west", size=10, y=first["y"] * 100
    )
    data = pd.concat([first, second], ignore_index=True)
    data["observed"] = data["y"] / 2
    data["weight"] = np.arange(len(data)) % 7
    run = fit_boosted_cv(
        data.sample(frac=1, random_state=7),
        engine,
        windows=2,
        horizon=4,
        rounds=3,
        model=regression(strategy=strategy, scale=True),
        static=["size"],
        categorical=["region"],
        past=["observed"],
        sample_weight="weight",
        max_history=35,
    )
    rows = run.validation_predictions
    actual = rows.merge(data, on=["unique_id", "ds"], validate="1:1")
    assert (actual["actual"] == actual["y"]).all()
    assert (actual["sample_weight"] == actual["weight"]).all()
    assert (actual["weight"] > 0).all()
    assert len(rows) == len(
        data[(data["ds"] >= first["ds"][47]) & (data["weight"] > 0)]
    )
    assert rows["n_train"].eq(35).all()
    losses = []
    for _, fold in actual.groupby("origin"):
        losses.append(
            np.average(
                abs(fold["prediction"] - fold["y"]), weights=fold["weight"]
            )
        )
    details = run.folds[run.folds["iteration"] == run.best_iteration]
    np.testing.assert_allclose(details["validation_mae"], losses)
    assert run.history["validation_mae"].min() == pytest.approx(np.mean(losses))
    assert len(run.fitted.training_rows) == (4 if strategy == "direct" else 1)
    assert len(run.predict()) == 8


def test_known_values_checked_at_issue_including_bridge():
    pytest.importorskip("lightgbm")
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(days=2)
    data["promo"] = np.arange(len(data)) % 4
    data["known_at"] = data["ds"] - pd.Timedelta(days=7)
    options = dict(windows=2, horizon=2, known=["promo"], rounds=2)
    run = fit_boosted_cv(data, **options)
    with pytest.raises(ValueError, match="future"):
        run.predict()
    future = pd.DataFrame(
        {
            "ds": pd.date_range(data["ds"][98], periods=4),
            "promo": [0, 1, 0, 1],
            "known_at": run.origin - pd.Timedelta(hours=1),
        }
    )
    assert len(run.predict(future=future)) == 2
    future.loc[0, "known_at"] = run.origin
    with pytest.raises(ValueError, match="known_at"):
        run.predict(future=future)
    data.loc[92, "known_at"] = data["ds"][94]
    with pytest.raises(ValueError, match="known_at"):
        fit_boosted_cv(data, **options)


def test_rejects_invalid_settings_and_windows():
    data = _data()
    with pytest.raises(ValueError, match="lightgbm"):
        fit_boosted_cv(data, "other", windows=1)
    with pytest.raises(TypeError, match="regression"):
        fit_boosted_cv(data, windows=1, model=object())
    with pytest.raises(ValueError, match="patience"):
        fit_boosted_cv(data, windows=1, patience=True)
    with pytest.raises(ValueError, match="history"):
        fit_boosted_cv(data, windows=100)
    with pytest.raises(ValueError, match="positive validation weight"):
        fit_boosted_cv(data.assign(w=0), windows=1, sample_weight="w")
    with pytest.raises(ValueError, match="positive sample_weight"):
        fit_boosted_cv(
            data.assign(w=(data["y"] == 99).astype(int)),
            windows=1,
            sample_weight="w",
        )
