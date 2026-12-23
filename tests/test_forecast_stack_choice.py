# SPDX-License-Identifier: SUL-1.0
"""A stack corrects a forecast only as far as that helped before."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")

_HOURS = 24 * 14


def _shops(count=12, seed=0):
    """Hourly sales with a strong day, noise and no trend."""
    rng = np.random.default_rng(seed)
    hour = np.arange(_HOURS)
    day = 100 + 80 * np.sin(2 * np.pi * hour / 24)
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": f"shop {name:02d}",
                "ds": pd.date_range("2025-01-01", periods=_HOURS, freq="h"),
                "y": day * rng.uniform(0.5, 2) + rng.normal(0, 8, _HOURS),
            }
        )
        for name in range(count)
    )


def _run(data, models, **options):
    schedule = {"horizon": 24, "windows": 4, "step": 24, "level": None}
    return forecast.run(data, models, freq="h", **schedule | options)


def _error(rows, truth):
    both = rows.merge(truth, on=["unique_id", "ds"])
    return (both["prediction"] - both["y"]).abs().mean()


def test_a_bad_candidate_does_not_spoil_the_best_one():
    """With three shops, each hour ahead has nine rows to learn from."""
    data = _shops(3)
    late = data["ds"] >= data["ds"].max() - pd.Timedelta(23, "h")
    models = {"daily": forecast.seasonal(24), "last": forecast.seasonal(1)}
    run = _run(data[~late], models)
    result = forecast.stack(run)
    always = forecast.stack(run, tested=False)
    errors = {
        name: _error(rows, data[late])
        for name, rows in (
            ("tested", result.future),
            ("always", always.future),
            ("daily", run.future[run.future["model"].eq("daily")]),
        )
    }
    assert errors["tested"] <= 1.01 * errors["daily"] < errors["always"]
    last = result.fits[result.fits["origin"].eq(result.cutoff)]
    assert last["plain"].eq("daily").all() and last["share"].lt(0.5).all()
    assert "share" not in always.fits
    # New forecasts get the same mix.
    live = forecast.predict(data[~late], models, horizon=24, freq="h")
    pd.testing.assert_frame_equal(
        result.apply(live)[["unique_id", "ds", "prediction"]],
        result.future[["unique_id", "ds", "prediction"]],
    )


def _higher(size):
    """Adds the same number to the value of a day before."""

    def predict(history, future, *, freq):
        rows = forecast.seasonal(24)(history, future, freq=freq)
        return rows.assign(prediction=rows["prediction"] + size)

    return predict


def test_a_correction_that_helps_stays():
    """Both candidates are too high at all dates, which is easy to learn."""
    run = _run(_shops(), {"high": _higher(30), "higher": _higher(60)})
    result = forecast.stack(run)
    shares = result.fits.groupby("origin")["share"].first().tolist()
    # The first date has no fit, and the second no proof of its fit.
    assert shares[:2] == [0, 0] and min(shares[2:]) >= 0.8
    dates = np.sort(result.backtest["origin"].unique())
    early = result.backtest[result.backtest["origin"].eq(dates[1])]
    high = run.backtest.query("model == 'high' and origin == @dates[1]")
    np.testing.assert_allclose(
        early.sort_values(["unique_id", "ds"])["prediction"],
        high.sort_values(["unique_id", "ds"])["prediction"],
    )


def test_later_outcomes_do_not_change_a_choice():
    """Each date decides from what was out by then."""
    data = _shops(4)
    changed = data.copy()
    late = changed["ds"] >= changed["ds"].max() - pd.Timedelta(23, "h")
    changed.loc[late, "y"] *= 9
    models = {"daily": forecast.seasonal(24), "last": forecast.seasonal(1)}
    before, after = (
        forecast.stack(_run(rows, models)) for rows in (data, changed)
    )
    columns = ["unique_id", "ds", "prediction"]
    pd.testing.assert_frame_equal(
        before.backtest[columns], after.backtest[columns]
    )
