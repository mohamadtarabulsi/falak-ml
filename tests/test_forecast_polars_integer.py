# SPDX-License-Identifier: SUL-1.0
"""Integer time grids through the Polars fit, validation and update APIs."""

import numpy as np
import pytest

from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _series(start=-12):
    return pl.DataFrame(
        {
            "ds": [start + i * 3 for i in range(20)],
            "y": [(i * i) % 11 for i in range(20)],
        }
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_same_as_elapsed_time(strategy):
    """Rescaling the clock leaves features, scores and forecasts intact."""
    data = _series().with_columns(available_at=pl.col("ds") + 1)
    dates = data.with_columns(
        pl.col("ds", "available_at").cast(pl.Datetime("ns"))
    )
    options = {
        "strategy": strategy,
        "windows": 3,
        "horizon": 2,
        "rolling": (3,),
    }
    ticks = polars_run(data.lazy(), freq=np.int64(3), **options)
    elapsed = polars_run(dates, freq="3ns", **options)
    for actual, expected in [
        (ticks.backtest, elapsed.backtest),
        (ticks.future, elapsed.future),
    ]:
        assert actual["ds"].dtype == pl.Int64
        assert actual["origin"].dtype == pl.Int64
        assert actual["ds"].equals(expected["ds"].cast(pl.Int64))
        assert actual["origin"].equals(expected["origin"].cast(pl.Int64))
        np.testing.assert_allclose(actual["prediction"], expected["prediction"])
    assert ticks.leaderboard.equals(elapsed.leaderboard)


@pytest.mark.parametrize("start", [-(2**63), 2**63 - 64])
def test_exact_tick_extremes(tmp_path, start):
    """CSV and checkpoints preserve every digit at both Int64 limits."""
    path = tmp_path / "history.csv"
    data = _series(start)
    data.write_csv(path)
    fitted = fit_polars(path, freq=3, horizon=2, strategy="recursive")
    assert fitted.predict()["ds"].to_list() == [start + 60, start + 63]
    original = fitted.checkpoint()
    fitted.resume(original)
    assert fitted.predict()["origin"].to_list() == [start + 60] * 2


def test_integer_known_plan_and_updates():
    """Require early knowledge and consecutive observations on the same grid."""
    data = _series().with_columns(promo=pl.lit(1), known_at=pl.lit(-20))
    fitted = fit_polars(data, known=("promo",), freq=3, horizon=2)
    plan = pl.DataFrame({"ds": [48, 51], "promo": [0, 1], "known_at": [47, 47]})
    baseline = fitted.predict(plan)
    with pytest.raises(ValueError, match="known_at"):
        fitted.predict(plan.with_columns(known_at=pl.lit(48)))
    checkpoint = fitted.checkpoint()
    arrival = pl.DataFrame({"ds": [48], "y": [1]})
    with pytest.raises(ValueError, match="consecutive"):
        fitted.update(arrival.with_columns(ds=pl.lit(49)))
    fitted.update(arrival)
    later = fitted.predict(plan.with_columns(ds=pl.col("ds") + 3))
    assert later["ds"].to_list() == [51, 54]
    assert fitted.resume(checkpoint).predict(plan).equals(baseline)


def test_release_equal_to_tick_is_not_available():
    """Neither training nor scoring sees an unreleased label."""
    data = _series().with_columns(
        available_at=pl.when(pl.col("ds") == 45)
        .then(48)
        .otherwise(pl.col("ds"))
    )
    options = {"horizon": 2, "windows": 2, "freq": 3, "lags": (2,)}
    baseline = polars_run(data, **options)
    altered = data.with_columns(
        y=pl.when(pl.col("ds") == 45).then(10000).otherwise(pl.col("y"))
    )
    changed = polars_run(altered, **options)
    assert baseline.future.equals(changed.future)
    assert baseline.backtest.equals(changed.backtest)
    assert baseline.backtest["y"].null_count() == 1
    assert baseline.leaderboard["n"].item() == 3
    with pytest.raises(ValueError, match="Unreleased"):
        fit_polars(data, freq=3, horizon=2)


@pytest.mark.parametrize("freq", [0, -1, True, 3.0, np.timedelta64(3, "D")])
def test_reject_invalid_integer_frequency(freq):
    with pytest.raises(ValueError, match="positive integer"):
        fit_polars(_series(), freq=freq, horizon=1)


@pytest.mark.parametrize("key", ["ds", "available_at", "known_at"])
@pytest.mark.parametrize("value", [3.5, "1.0", "2025-01-01", str(2**63)])
def test_reject_inexact_or_mixed_time_axes(key, value):
    data = _series().with_columns(promo=pl.lit(1), known_at=pl.lit(-20))
    with pytest.raises(ValueError, match=f"{key} requires signed"):
        fit_polars(
            data.with_columns(pl.lit(value).alias(key)),
            freq=3,
            horizon=2,
            known=("promo",),
        )


def test_grid_errors():
    with pytest.raises(ValueError, match="outside integer range"):
        fit_polars(_series(2**63 - 63), freq=3, horizon=2)
    with pytest.raises(ValueError, match="calendar"):
        fit_polars(_series(), freq=2, horizon=2)
    with pytest.raises(ValueError, match="ds"):
        fit_polars(_series(), horizon=2)
