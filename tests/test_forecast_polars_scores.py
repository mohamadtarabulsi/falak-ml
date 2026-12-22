# SPDX-License-Identifier: SUL-1.0
"""Cross-check calendar and integer calibration, overlap and release timing."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy

from falak_ml.forecast import polars_run, scoring

pl = pytest.importorskip("polars")


def _sales():
    return pl.DataFrame(
        [
            {
                "unique_id": uid,
                "ds": i,
                "available_at": i + (0 if i % 2 else 2),
                "y": i + shift,
            }
            for uid, shift in [("a", 0), ("b", 20)]
            for i in range(22)
        ]
    )


def _run(frame, **options):
    models = {
        "zero": dummy.DummyRegressor(strategy="constant", constant=0),
        "mean": dummy.DummyRegressor(),
    }
    return polars_run(
        frame,
        models,
        horizon=3,
        lags=(3,),
        step=1,
        windows=9,
        level=0.5,
        **options,
    )


@pytest.mark.parametrize("limit", [None, 3])
def test_intervals(limit):
    """Group errors by ID, model and lead. Ignore same-origin reports."""
    run = _run(_sales(), freq=1, calibration_window=limit)
    backtest = run.backtest.to_dicts()
    for row in backtest + run.future.to_dicts():
        group = [
            item
            for item in backtest
            if all(
                item[key] == row[key]
                for key in ("model", "unique_id", "horizon")
            )
            and item["available_at"] < row["origin"]
        ]
        group.sort(key=lambda x: (x["available_at"], x["origin"]))
        if limit:
            group = group[-limit:]
        assert row["n_calibration"] == len(group)
        if not group:
            assert row["lower"] is None and row["upper"] is None
            continue
        errors = [abs(item["y"] - item["prediction"]) for item in group]
        radius = sorted(errors)[len(errors) // 2]
        assert row["lower"] == pytest.approx(row["prediction"] - radius)
        assert row["upper"] == pytest.approx(row["prediction"] + radius)
    for metrics in run.leaderboard.to_dicts():
        scored = [
            item
            for item in backtest
            if item["model"] == metrics["model"]
            and item["lower"] is not None
            and item["y"] is not None
        ]
        assert metrics["n_intervals"] == len(scored)
        assert metrics["coverage"] == pytest.approx(
            np.mean([x["lower"] <= x["y"] <= x["upper"] for x in scored])
        )
        assert metrics["mean_width"] == pytest.approx(
            np.mean([x["upper"] - x["lower"] for x in scored])
        )


def test_calendar_parity():
    """Match the standard evaluator with dates and delayed releases."""
    start = date(2024, 2, 16)
    data = _sales()
    frame = data.with_columns(
        pl.Series(key, [start + timedelta(days=i) for i in data[key]])
        for key in ("ds", "available_at")
    )
    run = _run(frame, calibration_window=4)
    history = (
        pd.DataFrame(run.backtest.to_dicts())
        .dropna(subset=["y"])
        .rename(columns={"y": "actual"})
    )
    for table in [run.backtest, run.future]:
        expected = scoring.intervals(
            history, pd.DataFrame(table.to_dicts()), level=0.5, window=4
        )
        for key in ("lower", "upper", "n_calibration"):
            np.testing.assert_allclose(table[key].to_numpy(), expected[key])


def test_insufficient_history():
    """Leave both endpoints and coverage absent until the rank exists."""
    data = _sales().with_columns(
        available_at=pl.when(pl.col("ds") >= 16)
        .then(pl.col("ds") + 8)
        .otherwise(pl.col("ds"))
    )
    result = polars_run(
        data, horizon=2, windows=3, lags=(9,), freq=1, level=0.9
    )
    assert result.future["n_calibration"].sum() == 0
    assert result.future["lower"].null_count() == result.future.height
    assert result.leaderboard.row(0)[-3:] == (0, None, None)


@pytest.mark.parametrize(
    "args",
    [
        {"level": 1.0},
        {"level": False},
        {"level": np.nan},
        {"calibration_window": 2},
        {"level": 0.5, "calibration_window": True},
    ],
)
def test_invalid_settings(args):
    """Reject invalid calibration before the first fit."""
    with pytest.raises(ValueError, match="level|calibration_window"):
        polars_run(_sales(), horizon=1, windows=1, freq=1, **args)
