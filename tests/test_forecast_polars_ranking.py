# SPDX-License-Identifier: SUL-1.0
"""Compare native Polars rankings across model evaluation and selection."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml import forecast

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")


def _history():
    return pl.DataFrame(
        dict(
            unique_id=["a"] * 40,
            ds=range(40),
            y=range(40),
            available_at=range(40),
        )
    )


def _models():
    return {
        "near": DummyRegressor(strategy="constant", constant=36),
        "far": DummyRegressor(strategy="constant", constant=50),
    }


def _compare(**options):
    return forecast.polars_run(
        _history(), _models(), freq=1, horizon=1, windows=3, **options
    )


def test_direction_cost_and_ties():
    """A better value can lose to a better direction when misses cost more."""
    base = _compare()
    assert "reference" not in base.backtest.columns
    assert "miss_rate" not in base.leaderboard.columns
    assert base.leaderboard["model"].to_list() == ["near", "far"]
    ranked = _compare(direction_penalty=11)
    assert ranked.leaderboard["model"].to_list() == ["far", "near"]
    assert ranked.leaderboard["loss"].to_list() == [12, 13]
    assert ranked.leaderboard["miss_rate"].to_list() == [0, 1]
    assert ranked.leaderboard["mae"].to_list() == [12, 2]
    assert _compare(direction_penalty=10).leaderboard["model"][0] == "near"
    assert _compare(direction=True).leaderboard["model"][0] == "far"
    testing.assert_frame_equal(ranked.future, base.future)
    testing.assert_frame_equal(ranked.backtest.drop("reference"), base.backtest)


@pytest.mark.parametrize(
    "options",
    [
        dict(metric="balanced"),
        dict(metric=forecast.Ranking(direction=0.65)),
        dict(metric="rmse", direction_penalty=5),
        dict(metric="wape", direction_penalty=0.1),
        dict(metric="smape", direction=True),
        dict(direction_penalty=0),
    ],
)
def test_comparison_matches_tuning(options):
    """Rank the same released observations and leads in both workflows."""
    settings = dict(
        freq=1, horizon=[1, 3], windows=5, horizon_weight=[3, 0, 1], **options
    )
    ranked = forecast.polars_run(_history(), _models(), **settings)
    tuned = forecast.tune_polars(_history(), _models(), **settings)
    testing.assert_frame_equal(
        ranked.leaderboard.select(tuned.leaderboard.columns), tuned.leaderboard
    )
    assert ranked.leaderboard["model"][0] == tuned.best_model


def test_weighted_intervals_and_value_metrics():
    """Direct arithmetic checks include every supported interval only once."""
    run = forecast.polars_run(
        _history(),
        _models(),
        freq=1,
        windows=6,
        horizon=[1, 3],
        levels=[0.8, 0.5],
        horizon_weight=[3, 0, 1],
    )
    assert run.leaderboard.height == 4
    for name, level in [("near", 0.8), ("far", 0.5)]:
        rows = run.backtest.filter(model=name, level=level)
        scores = run.leaderboard.filter(model=name, level=level).row(
            0, named=True
        )
        assert scores["n"] == 12
        weights = np.where(rows["horizon"].to_numpy() == 1, 3, 1)
        actual = rows["y"].to_numpy()
        errors = np.abs(actual - rows["prediction"].to_numpy())
        assert scores["mae"] == pytest.approx(
            np.average(errors, weights=weights)
        )
        assert scores["rmse"] == pytest.approx(
            np.sqrt(np.average(errors**2, weights=weights))
        )
        assert scores["wape"] == pytest.approx(
            np.dot(weights, errors) / np.dot(weights, actual)
        )
        lower = rows["lower"].to_numpy()
        upper = rows["upper"].to_numpy()
        valid = np.isfinite(lower) & np.isfinite(upper)
        assert 0 < scores["n_intervals"] == valid.sum() < 12
        assert scores["mean_width"] == pytest.approx(
            np.average((upper - lower)[valid], weights=weights[valid])
        )
        hits = (actual >= lower) & (actual <= upper)
        assert scores["coverage"] == pytest.approx(
            np.average(hits[valid], weights=weights[valid])
        )


def test_delayed_labels_and_zero_lead_weight():
    """Only earlier releases can anchor direction, even at a sparse lead."""
    data = _history().with_columns(pl.col("available_at") + 2)
    result = forecast.polars_run(
        data,
        _models(),
        freq=1,
        horizon=[1, 3],
        lags=[4],
        windows=2,
        horizon_weight=[0, 0, 1],
        direction=True,
        level=0.95,
    )
    near = result.backtest.filter(model="near")
    assert near["reference"].to_list() == [31, 31, 34, 34]
    assert near["y"].to_list() == [34, 36, 37, None]
    scores = result.leaderboard.filter(model="near").row(0, named=True)
    assert scores["n"] == 1
    assert scores["miss_rate"] == scores["mae"] == 0
    assert scores["n_intervals"] == 0
    assert scores["coverage"] is scores["mean_width"] is None
    assert result.leaderboard.schema["coverage"] == pl.Float64


@pytest.mark.parametrize("run", [forecast.polars_run, forecast.tune_polars])
def test_undefined_wape(run):
    """Reject undefined ranking costs but allow null informational WAPE."""
    frame = _history().with_columns(pl.lit(0).alias("y"))
    settings = dict(horizon=1, freq=1, windows=3)
    with pytest.raises(ValueError, match="WAPE needs"):
        run(frame, _models(), metric="wape", **settings)
    if run is forecast.polars_run:
        scores = run(frame, _models(), metric="rmse", **settings).leaderboard
        assert scores["wape"].null_count() == 2
        assert scores.schema["wape"] == pl.Float64


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (dict(direction=True, direction_penalty=2), "either direction"),
        (dict(metric="balanced", direction=True), "already accounts"),
        (dict(metric="unknown"), "metric must"),
        (dict(horizon_weight=[False]), "numeric horizon_weight"),
        (dict(direction_penalty=np.inf), "direction_penalty"),
    ],
)
def test_bad_objectives(options, match):
    """Check scoring configuration before any estimator sees data."""
    with pytest.raises(ValueError, match=match):
        _compare(**options)


def test_no_weight_for_requested_leads():
    """Reject nonzero weights only on leads omitted from the forecast."""
    with pytest.raises(ValueError, match="No requested lead"):
        forecast.polars_run(
            _history(),
            _models(),
            freq=1,
            windows=3,
            horizon=[1, 3],
            horizon_weight=[0, 1, 0],
        )
