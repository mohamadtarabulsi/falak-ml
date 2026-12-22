# SPDX-License-Identifier: SUL-1.0
"""Check rolling regression forecasts against independent unequal fits."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.panel import prepare


def _sample():
    rng = np.random.default_rng(252)
    rows = [
        pd.DataFrame(
            {
                "unique_id": str(series),
                "ds": pd.date_range(end="2025-03-01", periods=size),
                "y": rng.normal(float(series), size=size).cumsum(),
            }
        )
        for series, size in enumerate((58, 73, 84))
    ]
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("interval", [False, 2, True])
@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_unequal_backtests_reproduce_independent_fits(strategy, interval):
    data = _sample().sample(frac=1.0, random_state=45)
    model = forecast.regression(strategy=strategy)
    run = forecast.regression_backtest(
        data, {"pooled": model}, horizon=3, windows=4, step=1, refit=interval
    )
    state = None
    assert len(run.predictions) == 36
    for index, (origin, frame) in enumerate(run.predictions.groupby("origin")):
        history = data[data.ds < origin]
        if state is None or (interval and index % interval == 0):
            state = forecast.fit_regression(history, model, horizon=3)
        else:
            state.update(history[history.ds >= state.origin])
        np.testing.assert_allclose(
            frame.sort_values(["unique_id", "ds"])["prediction"],
            state.predict()["prediction"],
        )


def test_late_targets_are_excluded_before_trimming_history():
    data = _sample()
    data["available_at"] = data.ds + pd.Timedelta(2, "D")
    origin = data.ds.max() - pd.Timedelta(2, "D")
    options = dict(
        models={"test": forecast.regression()},
        horizon=3,
        windows=1,
        max_history=64,
    )
    baseline = forecast.regression_backtest(data, **options)
    data.loc[data.available_at >= origin, "y"] += 500
    after = forecast.regression_backtest(data, **options)
    pd.testing.assert_frame_equal(baseline.fitted, after.fitted)
    np.testing.assert_allclose(
        baseline.predictions.prediction, after.predictions.prediction
    )
    issued = baseline.fitted.merge(data, on=["unique_id", "ds"])
    assert len(issued) == len(baseline.fitted)
    assert (issued.available_at < origin).all()
    assert baseline.fitted.groupby("unique_id").size().nunique() == 2


@pytest.mark.parametrize("row", [10, 57, 130, 165])
def test_missing_period_or_end_is_still_invalid(row):
    with pytest.raises(ValueError, match="dense calendar"):
        forecast.regression_backtest(
            _sample().drop(index=row),
            {"model": forecast.regression()},
            horizon=2,
            windows=2,
        )


def test_calendar_suffix_and_missing_common_history():
    data = _sample()
    with pytest.raises(TypeError, match="boolean"):
        prepare(data, allow_unequal_starts="no")
    first = data.loc[data.unique_id == "0", "ds"].min()
    data.loc[data.ds >= first, "y"] = np.nan
    with pytest.raises(ValueError, match="observed history"):
        prepare(data, allow_unequal_starts=True)
    data.loc[data.ds == first, "y"] = 0
    panel = prepare(data, allow_unequal_starts=True)
    assert panel.dates.max() == first
    assert len(panel.all_rows) == len(data)
