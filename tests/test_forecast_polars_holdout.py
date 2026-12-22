# SPDX-License-Identifier: SUL-1.0
"""Verify independent scoring periods for Polars candidate comparisons."""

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


def _tune(data, **options):
    return forecast.tune_polars(
        data,
        {"near": _constant(35), "far": _constant(50)},
        freq=1,
        windows=3,
        horizon=1,
        **options,
    )


def test_reserved_values_change_only_holdout_scores():
    """A model winning the last three dates cannot win retrospectively."""
    frame = _history()
    changed = frame.with_columns(
        pl.when(pl.col("ds") >= 37).then(50).otherwise(pl.col("y")).alias("y")
    )
    tuned = _tune(frame, holdout=3)
    shifted = _tune(changed.lazy(), holdout=3)
    assert tuned.best_model == shifted.best_model == "near"
    assert _tune(changed).best_model == "far"
    assert tuned.backtest.equals(shifted.backtest)
    assert tuned.leaderboard.equals(shifted.leaderboard)
    assert tuned.holdout["mae"].item() == pytest.approx(3)
    assert shifted.holdout["mae"].item() == pytest.approx(15)
    assert shifted.holdout_predictions["model"].unique().to_list() == ["near"]
    assert shifted.holdout_predictions["ds"].to_list() == [37, 38, 39]
    assert shifted.fitted.predict()["ds"].item() == 40


def test_same_day_label_is_hidden_from_selection():
    """Freeze candidate scores as of the first reserved forecast."""
    frame = _history().with_columns(
        pl.when(pl.col("ds") == 36)
        .then(37)
        .otherwise(pl.col("ds"))
        .alias("available_at")
    )
    tuned = _tune(frame, holdout=3, lags=(2,), direction_penalty=7)
    assert tuned.leaderboard["n"].to_list() == [2, 2]
    assert tuned.backtest.filter(pl.col("ds") == 36)["y"].null_count() == 2
    assert tuned.holdout_predictions["reference"].to_list() == [35, 37, 38]
    score = tuned.holdout
    assert score["loss"].item() == pytest.approx(
        score["mae"].item() + 7 * score["miss_rate"].item()
    )


@pytest.mark.parametrize("refit", [True, False, 2])
@pytest.mark.parametrize("step", [1, None, 6])
def test_sparse_leads_with_staggered_starts(step, refit):
    """Overlapping windows can occur within either period but never across."""
    first = _history()
    second = first.tail(30).with_columns(pl.lit("b").alias("unique_id"))
    frame = pl.concat([second, first]).reverse()
    tuned = forecast.tune_polars(
        frame,
        {"ridge": Ridge()},
        horizon=[1, 4],
        windows=2,
        holdout=3,
        step=step,
        freq=1,
        refit=refit,
        metric="balanced",
        lags=(1, 2),
    )
    expected = forecast.polars_cv(
        frame,
        {"ridge": Ridge()},
        horizon=[1, 4],
        windows=3,
        step=step,
        freq=1,
        refit=refit,
        include_reference=True,
        lags=(1, 2),
    )
    assert tuned.holdout_predictions.equals(expected)
    assert tuned.holdout["n"].item() == 12
    assert tuned.holdout["loss"].is_finite().all()
    assert tuned.backtest["ds"].max() == 35 - 2 * (step or 4)
    assert tuned.backtest["ds"].max() < expected["ds"].min()


def test_known_future_rows_are_excluded_from_reserved_history(tmp_path):
    """Trailing dates supply covariates only, including from a Parquet file."""
    frame = _history().with_columns(
        pl.col("ds").alias("known"),
        pl.lit(0).alias("known_at"),
        pl.when(pl.col("ds") < 38).then(pl.col("y")).alias("y"),
    )
    path = tmp_path / "history.parquet"
    frame.write_parquet(path)
    tuned = forecast.tune_polars(
        path,
        {"ols": LinearRegression(), "ridge": Ridge()},
        freq=1,
        windows=2,
        horizon=2,
        holdout=1,
        known=("known",),
        time_limit=1e-9,
    )
    assert tuned.search.completed == 1
    assert tuned.holdout_predictions["ds"].to_list() == [36, 37]
    assert tuned.holdout["mae"].item() == pytest.approx(0.0, abs=1e-9)
    assert tuned.fitted.predict()["ds"].to_list() == [38, 39]


def test_no_reserved_windows_by_default():
    """Retain all selection windows unless a separate period is requested."""
    tuned = _tune(_history())
    assert tuned.holdout is None
    assert tuned.holdout_predictions is None
    assert tuned.backtest["ds"].max() == 39


@pytest.mark.parametrize("count", [0, False, 1.5, -1, 40, 100])
def test_bad_or_impossible_holdout(count):
    """A split needs positive counts and history before the reserved period."""
    with pytest.raises(ValueError, match="holdout"):
        _tune(_history(), holdout=count)


def test_series_must_exist_before_first_reserved_origin():
    """A series cannot silently disappear from model selection."""
    frame = _history()
    second = frame.tail(3).with_columns(pl.lit("b").alias("unique_id"))
    with pytest.raises(ValueError, match="before holdout"):
        _tune(pl.concat([frame, second]), holdout=3)


def test_entirely_unreleased_holdout():
    """Do not present an empty evaluation as a measured result."""
    frame = _history().with_columns(
        pl.when(pl.col("ds") >= 37)
        .then(40)
        .otherwise(pl.col("ds"))
        .alias("available_at")
    )
    with pytest.raises(ValueError, match="released outcomes"):
        _tune(frame, holdout=3, lags=(4,))
