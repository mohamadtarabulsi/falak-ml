# SPDX-License-Identifier: SUL-1.0
"""Test release-aware model selection on native Polars panels."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge

from falak_ml import forecast

pl = pytest.importorskip("polars")


def _history():
    return pl.DataFrame(
        {
            "unique_id": ["a"] * 40,
            "ds": range(40),
            "y": range(40),
            "available_at": range(40),
        }
    )


def _constant(value):
    return DummyRegressor(strategy="constant", constant=value)


def _tune(**options):
    return forecast.tune_polars(
        _history(),
        {"near": _constant(36), "far": _constant(50)},
        freq=1,
        windows=3,
        horizon=1,
        **options,
    )


def test_rank_by_value_direction_or_cost():
    """A costly wrong sign changes both the winner and the final fit."""
    best = _tune(fitted=True)
    assert best.best_model == "near"
    assert best.search is None
    assert best.leaderboard["mae"].to_list() == [2.0, 12.0]
    assert best.leaderboard["miss_rate"].to_list() == [1.0, 0.0]
    assert best.fitted.fitted_values().height == 33
    assert best.fitted.predict()["prediction"].to_list() == [36.0]
    assert _tune(direction=True).best_model == "far"
    ranked = _tune(direction_penalty=11)
    assert ranked.best_model == "far"
    assert ranked.leaderboard["loss"].to_list() == [12.0, 13.0]
    assert ranked.fitted.predict()["prediction"].to_list() == [50.0]
    assert _tune(direction_penalty=10).best_model == "near"
    scaled = _tune(metric="smape")
    expected = 200 * np.mean([1 / 73, 2 / 74, 3 / 75])
    assert scaled.leaderboard["smape"][0] == pytest.approx(expected)


def test_sparse_leads_and_balance():
    """Report every prediction while scoring only positive weight leads."""
    result = forecast.tune_polars(
        _history(),
        {"flat": _constant(36)},
        freq=1,
        windows=3,
        horizon=(1, 3),
        horizon_weight=(1, 0, 0),
        metric="balanced",
    )
    assert result.backtest["horizon"].to_list() == [1, 3] * 3
    assert result.backtest["reference"].to_list() == [30, 30, 33, 33, 36, 36]
    scores = result.leaderboard.row(0, named=True)
    assert scores["n"] == 3
    assert scores["mae"] == pytest.approx(8 / 3)
    assert scores["miss_rate"] == pytest.approx(1 / 3)
    assert scores["error_direction"] == scores["miss_rate"]
    assert scores["error_value"] * 200 == pytest.approx(scores["smape"])
    assert 0 < scores["loss"] < 1


def test_direction_reference_uses_releases():
    """The last visible target can differ from the preceding timestamp."""
    frame = _history().with_columns(pl.col("available_at") + 2)
    tuned = forecast.tune_polars(
        frame,
        {"flat": _constant(36)},
        freq=1,
        windows=3,
        horizon=1,
        lags=(4,),
    )
    assert tuned.backtest["reference"].to_list() == [34, 35, 36]
    assert tuned.backtest["y"].to_list() == [37, None, None]
    assert tuned.leaderboard["n"][0] == 1
    assert tuned.leaderboard["miss_rate"][0] == 0
    with pytest.raises(ValueError, match="released outcomes"):
        forecast.tune_polars(
            frame,
            {"flat": _constant(36)},
            freq=1,
            windows=2,
            horizon=1,
            lags=(4,),
        )


def test_multi_panel_unordered_releases():
    """Pick the latest observed step for each series, even after a backfill."""
    a = _history().with_columns(
        pl.when(pl.col("ds") == 36)
        .then(39)
        .otherwise(pl.col("ds"))
        .alias("available_at")
    )
    b = _history().with_columns(unique_id=pl.lit("b"), y=100 - pl.col("y"))
    result = forecast.tune_polars(
        pl.concat([b, a]).reverse(),
        {"flat": _constant(36)},
        freq=1,
        windows=3,
        horizon=1,
        lags=(7,),
    )
    assert result.leaderboard["n"][0] == 6
    assert result.leaderboard["miss_rate"][0] == pytest.approx(2 / 6)
    rows = result.backtest.sort("unique_id", "origin")
    assert rows["reference"].to_list() == [35, 37, 38, 64, 63, 62]


@pytest.mark.parametrize("source", ["lazy", "csv", "parquet"])
def test_native_sources_and_transforms(tmp_path, monkeypatch, source):
    """Compare feature sets using one snapshot and cloned estimators."""

    def fail(*args, **kwargs):
        del args, kwargs
        raise AssertionError("Native input must stay in Polars")

    monkeypatch.setattr(pl.DataFrame, "to_pandas", fail)
    frame = _history().with_columns(
        weight=pl.lit(1.0),
        price=pl.col("y") + 1,
        known_at=pl.lit(0),
        size=pl.lit(5.0),
        volume=pl.lit(10.0),
    )
    data = tmp_path / f"history.{source}"
    if source == "lazy":
        data = frame.lazy()
    elif source == "csv":
        frame.write_csv(data)
    else:
        frame.write_parquet(data)
    model = LinearRegression()
    plans = {
        "linear": {"lags": (1,), "strategy": "recursive"},
        "ridge": {"log1p": True, "scale": True, "lags": (3, 5)},
    }
    result = forecast.tune_polars(
        data,
        {"ridge": Ridge(), "linear": model},
        freq=1,
        windows=3,
        horizon=2,
        refit=2,
        configurations=plans,
        sample_weight="weight",
        known=("price",),
        static=("size",),
        past=("volume",),
        fit_kwargs={"linear": {}},
    )
    assert not hasattr(model, "coef_")
    assert result.best_model == "linear"
    assert result.leaderboard["mae"][0] < 1e-10
    assert result.backtest.height == 12
    assert isinstance(result.backtest, pl.DataFrame)


@pytest.mark.parametrize(
    "budget,count,reason",
    [
        ({"patience": 1}, 2, "patience"),
        ({"time_limit": 1e-9}, 1, "time_limit"),
        ({"time_limit": 99}, 3, None),
    ],
)
def test_stopping_and_stable_ties(budget, count, reason):
    result = forecast.tune_polars(
        _history(),
        {key: _constant(44) for key in ("z", "a", "b")},
        freq=1,
        horizon=1,
        windows=2,
        **budget,
    )
    assert result.search.requested == 3
    assert result.search.completed == result.leaderboard.height == count
    assert result.search.stopped_by == reason
    assert result.best_model == "z"
    assert result.backtest.height == count * 2


@pytest.mark.parametrize(
    "settings,pattern",
    [
        ({"configurations": {"typo": {}}}, "candidate names"),
        ({"configurations": {"near": None}}, "options for near"),
        ({"configurations": {"far": {"freq": 2}}}, "options for far"),
        ({"configurations": {"far": {"known": ("index",)}}}, "options for"),
        ({"configurations": {"near": {"unknown": True}}}, "options for"),
        ({"groupby": "region"}, "groupby"),
        ({"not_valid": 0}, "Unexpected"),
    ],
)
def test_bad_configurations(settings, pattern):
    with pytest.raises(ValueError, match=pattern):
        _tune(**settings)


def test_reference_opt_in():
    options = dict(horizon=1, windows=1, freq=1)
    frame = _history()
    models = {"test": _constant(40)}
    assert "reference" not in forecast.polars_cv(frame, models, **options)
    with pytest.raises(ValueError, match="include_reference"):
        forecast.polars_cv(frame, models, include_reference=1, **options)


@pytest.mark.parametrize("per_candidate", [True, False])
def test_sparse_feature_snapshot(per_candidate):
    """Selection and refit should use the same lead masks as plain CV."""
    data = _history().with_columns(
        p=pl.col("ds"), q=None, known_at=pl.col("ds") - 1
    )
    mask = {"known_by_horizon": {1: ["p"], 2: []}}
    settings = {"configurations": {"one": mask}} if per_candidate else mask
    args = dict(freq=1, windows=2, horizon=2, known=("p", "q"))
    models = {"one": Ridge()}
    expected = forecast.polars_cv(
        data, models, include_reference=True, **mask, **args
    )
    actual = forecast.tune_polars(data.lazy(), models, **settings, **args)
    assert expected.equals(actual.backtest)
    with pytest.raises(ValueError, match="known|missing"):
        forecast.tune_polars(
            data.with_columns(p=None), models, **settings, **args
        )
    with pytest.raises(ValueError, match="known"):
        forecast.tune_polars(
            data,
            {**models, "needs_both": Ridge()},
            configurations={"one": mask},
            **args,
        )
