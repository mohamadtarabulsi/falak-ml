# SPDX-License-Identifier: SUL-1.0
"""Tests native tree boosting on release-aware panel splits."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _boosting_engines as engines
from falak_ml.forecast import persistence
from falak_ml.forecast.boosting import fit_boosted_regression
from falak_ml.forecast.regression import regression

_ENGINES = ("lightgbm", "catboost", "xgboost")
_DATES = pd.date_range("2023-01-01", periods=100)


def _single():
    return pd.DataFrame({"ds": _DATES, "y": np.r_[np.arange(80), np.zeros(20)]})


def _panel():
    """Simulates ragged starts and release delays on both sides of cutoff."""
    frames = []
    for i in range(3):
        series = _single().assign(
            unique_id=str(i),
            region=f"region {i}",
            kind=i % 2,
            weight=i + 1,
            capacity=i,
            promo=np.arange(100) % 2,
            weather=i,
            known_at=_DATES[0],
            available_at=_DATES,
        )
        series.loc[[79, 82], "available_at"] = _DATES[[80, 84]]
        series.loc[[5, 90], "known_at"] = _DATES[[5, 90]]
        series.loc[[10, 95], "weight"] = 0
        series["y"] += i
        frames.append(series.iloc[i:])
    return pd.concat(frames).sample(frac=1, random_state=42)


def _model(strategy):
    return regression(
        scale=False,
        calendar=False,
        strategy=strategy,
        lags=(1,),
        windows=(),
        ewm=(),
    )


def _stacked(frame, engine="lightgbm"):
    return fit_boosted_regression(
        frame,
        engine,
        model=_model("stacked"),
        validation_size=20,
        rounds=20,
        patience=3,
        categorical=["region", "kind"],
        static=["capacity"],
        past=["weather"],
        known=["promo"],
        known_by_horizon={3: []},
        horizon=[1, 3],
        sample_weight="weight",
    )


@pytest.mark.parametrize("engine", _ENGINES)
def test_weighted_categorical_stacked(engine):
    pytest.importorskip(engine)
    result = _stacked(_panel(), engine)
    report = result.validation
    assert report["horizon"].tolist() == [1, 3]
    assert report["engine"].tolist() == [engine] * 2
    assert report["best_iteration"].nunique() == 1
    # Purge date 79 on the boundary and date 10 with zero weight. Only
    # lead 1 uses the late promo at date 5. Series start at 0, 1 and 2.
    assert report["training_rows"].tolist() == [
        3 * (79 - 1 - 2) - 3,
        3 * (79 - 3 - 1) - 3,
    ]
    for row in report.itertuples():
        assert row.cutoff == _DATES[80]
        rows = result.validation_predictions.query("horizon == @row.horizon")
        # Origins 80, 83 and 84 lack released lag values. The late promo
        # removes 90 for lead 1 only. Zero weight removes both leads at 95.
        expected = set(range(80, 101 - row.horizon)) - {
            80,
            83,
            84,
            96 - row.horizon,
        }
        if row.horizon == 1:
            expected.remove(90)
        assert set(rows["origin"]) == set(_DATES[sorted(expected)])
        assert row.validation_rows == len(rows) == 3 * len(expected)
        expected_weights = rows["unique_id"].astype(int) + 1
        np.testing.assert_array_equal(rows["sample_weight"], expected_weights)
        error = abs(rows["actual"] - rows["prediction"])
        assert row.validation_mae == pytest.approx(
            np.average(error, weights=expected_weights)
        )
    future = result.fitted.make_future_dataframe().assign(
        promo=1, known_at=_DATES[0]
    )
    forecasts = result.predict(future=future)
    one = result.fitted.subset(["2"]).predict(
        future=future.query("unique_id == '2'")
    )
    assert len(forecasts) == 6
    np.testing.assert_allclose(
        forecasts.query("unique_id == '2'")["prediction"], one["prediction"]
    )
    with pytest.raises(ValueError, match="one-hot"):
        result.fitted.predict(
            future=future, before_predict=lambda data: data * 0
        )


@pytest.mark.parametrize("engine", _ENGINES)
def test_real_stopping(engine):
    pytest.importorskip(engine)
    result = fit_boosted_regression(
        _single().assign(y=np.r_[np.arange(80) % 2, np.zeros(20)]),
        engine,
        model=_model("recursive"),
        validation_size=20,
        rounds=40,
        patience=3,
    )
    assert 1 <= result.validation["best_iteration"].item() < 40
    assert np.isfinite(result.predict()["prediction"]).all()
    assert len(result.validation_predictions) == 20


def test_unreleased_and_validation_labels_never_enter_training(monkeypatch):
    pytest.importorskip("lightgbm")
    samples = []
    fit = engines.fit

    def record(options, columns, train, valid):
        samples.append((train, valid))
        return fit(options, columns, train, valid)

    monkeypatch.setattr(engines, "fit", record)
    data = _panel()
    _stacked(data)
    data.loc[data.available_at >= _DATES[80], "y"] += 1000
    _stacked(data)
    assert len(samples) == 2
    first, first_valid = samples[0]
    second, second_valid = samples[1]
    pd.testing.assert_frame_equal(first.features, second.features)
    np.testing.assert_array_equal(first.target, second.target)
    np.testing.assert_array_equal(first.weights, second.weights)
    np.testing.assert_allclose(first_valid.target + 1000, second_valid.target)


def test_direct_leads():
    pytest.importorskip("lightgbm")
    fit = fit_boosted_regression(
        _single(),
        model=_model("direct"),
        validation_size=3,
        horizon=[1, 3],
        rounds=4,
    )
    assert fit.validation["validation_rows"].tolist() == [3, 1]
    assert fit.validation["training_rows"].tolist() == [96, 94]
    assert len(fit.predict()) == 2


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"engine": "other"}, "lightgbm"),
        ({"depth": 13}, "depth"),
        ({"seed": -1}, "seed"),
        ({"learning_rate": np.nan}, "learning_rate"),
        ({"patience": False}, "patience"),
        ({"rounds": 0}, "rounds"),
        ({"validation_size": 100}, "validation_size"),
        ({"validation_size": False}, "validation_size"),
        ({"validation_size": 0, "issue_at": _DATES[-1]}, "validation_size"),
        ({"model": regression(scale=True)}, "scale=False"),
        (
            {"horizon": 2, "model": _model("stacked"), "validation_size": 1},
            "validation examples for lead 2",
        ),
        ({"validation_size": 99}, "training examples"),
    ],
)
def test_rejects_invalid_configuration(options, message):
    arguments = {"validation_size": 20, **options}
    with pytest.raises(ValueError, match=message):
        fit_boosted_regression(_single(), **arguments)


def test_rejects_unsupported_training():
    with pytest.raises(TypeError, match="specification"):
        fit_boosted_regression(_single(), model=object(), validation_size=20)
    with pytest.raises(ValueError, match="varying training"):
        fit_boosted_regression(_single().assign(y=0), validation_size=20)
    data = _panel()
    data.loc[(data.unique_id == "1") & (data.ds < _DATES[80]), "weight"] = 0
    with pytest.raises(ValueError, match="Every category"):
        _stacked(data)
    data.loc[data.ds >= _DATES[80], "weight"] = 0
    with pytest.raises(ValueError, match="validation examples"):
        _stacked(data)


def test_missing_engine(monkeypatch):
    monkeypatch.setitem(sys.modules, "xgboost", None)
    with pytest.raises(ImportError, match="Install xgboost"):
        fit_boosted_regression(_single(), "xgboost", validation_size=10)


@pytest.mark.parametrize("engine", _ENGINES)
def test_without_validation_all_rows_train_the_given_rounds(engine, tmp_path):
    library = pytest.importorskip(engine)
    data = _panel()[["unique_id", "ds", "y", "region"]]
    data["y"] += 5 * np.sin(data.ds.dt.day_of_year)
    result = fit_boosted_regression(
        data,
        engine,
        validation_size=0,
        model=_model("direct"),
        rounds=15,
        categorical=["region"],
    )
    data = data.sort_values(["unique_id", "ds"], ignore_index=True)
    lag = data.groupby("unique_id").y.shift()
    label = data.region.str[-1].astype(int)
    if engine != "catboost":
        label = label.astype("category")
    table = pd.DataFrame({"lag": lag, "label": label})
    last = data.groupby("unique_id").tail(1)
    query = table.loc[last.index].assign(lag=last.y)
    table, target = table[lag.notna()], data.y[lag.notna()]
    if engine == "lightgbm":
        params = {"max_depth": 6, "learning_rate": 0.05, "min_data_in_leaf": 2}
        params |= {"num_threads": 1, "verbosity": -1}
        alone = library.train(params, library.Dataset(table, target), 15)
    elif engine == "xgboost":
        alone = library.XGBRegressor(
            n_estimators=15,
            learning_rate=0.05,
            tree_method="hist",
            enable_categorical=True,
        ).fit(table, target)
    else:
        alone = library.CatBoostRegressor(
            n_estimators=15,
            learning_rate=0.05,
            random_seed=0,
            thread_count=1,
            cat_features=["label"],
            verbose=False,
            allow_writing_files=False,
        ).fit(table, target)
    points = result.predict()
    np.testing.assert_allclose(points.prediction, alone.predict(query), 1e-5)
    assert result.validation.empty and result.validation_predictions.empty
    persistence.save_regression(result.fitted, tmp_path / "model")
    opened = persistence.load_regression(tmp_path / "model", trusted=True)
    pd.testing.assert_frame_equal(opened.predict(), points)
