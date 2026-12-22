# SPDX-License-Identifier: SUL-1.0
"""Checks that forecasts read only the rows they need from a longer plan."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import lag_transforms

_LAST = pd.Timestamp("2025-03-01")
_KNOWN = {"horizon": 3, "known": ["promo"]}


def _data():
    """Two stores with 60 days, a plan for three more and a longer one.

    The later days of the longer plan are not filled in yet.
    """
    dates = pd.date_range(end=_LAST + pd.Timedelta(7, "D"), periods=67)
    rows = pd.MultiIndex.from_product(
        [["a", "b"], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    day = np.arange(len(rows)) % 67
    rows["promo"] = (day % 5 == 0).astype(float)
    rows["y"] = 20 + day % 7 + 4 * rows["promo"] + day**2 % 11
    rows["known_at"] = pd.Timestamp("2024-12-01")
    history = rows[rows["ds"] <= _LAST]
    year = rows[rows["ds"] > _LAST].drop(columns="y")
    later = year["ds"] > _LAST + pd.Timedelta(3, "D")
    plan = year[~later].reset_index(drop=True)
    year.loc[later, "promo"] = np.nan
    year.loc[later, "known_at"] = pd.Timestamp("2026-01-01")
    year = year.sample(frac=1, random_state=1).reset_index(drop=True)
    return history.reset_index(drop=True), plan, year


def _regression(history, **options):
    return forecast.fit_regression(
        history, forecast.regression(strategy="direct"), **_KNOWN, **options
    )


def _predictor(history, **options):
    fitted = forecast.Predictor(**_KNOWN, **options)
    return fitted.fit(history, {"ridge": forecast.regression()}, windows=2)


def _grouped(history):
    lags = {1: [lag_transforms.Lag(1)]}
    return forecast.fit_grouped_regression(
        history, groups=[forecast.LagGroup(lags)], **_KNOWN
    )


def _delayed(history):
    released = history["ds"] + pd.Timedelta(12, "h")
    return forecast.fit_delayed(
        history.assign(available_at=released),
        origin=_LAST + pd.Timedelta(1, "D"),
        **_KNOWN,
    )


_ROUTES = {
    "missing_future": lambda history: lambda plan: forecast.missing_future(
        history, plan, **_KNOWN
    ),
    "predict_staggered": lambda history: lambda plan: (
        forecast.predict_staggered(history, future=plan, **_KNOWN)
    ),
    "regression": lambda history: lambda plan: _regression(history).predict(
        future=plan
    ),
    "inputs by lead": lambda history: lambda plan: _regression(
        history, known_by_horizon={3: ()}
    ).predict(future=plan),
    "missing rows": lambda history: _regression(history).get_missing_future,
    "one series": lambda history: lambda plan: forecast.incremental_regression(
        _regression(history)
    ).predict(ids=["a"], future=plan[plan["unique_id"] == "a"]),
    "delayed": lambda history: lambda plan: _delayed(history).predict(
        future=plan
    ),
    "grouped": lambda history: lambda plan: _grouped(history).predict(
        future=plan
    ),
    "predictor": lambda history: _predictor(history).predict,
    "backup": lambda history: _predictor(
        history, missing_inputs="fallback"
    ).predict,
    "panel": lambda history: lambda plan: _predictor(history).predict_panel(
        history, plan
    ),
    "staggered": lambda history: forecast.StaggeredPredictor(
        forecast.Predictor(**_KNOWN)
    )
    .fit(history, {"ridge": forecast.regression()}, windows=2)
    .predict,
}


@pytest.mark.parametrize("route", _ROUTES)
def test_later_rows_are_ignored(route):
    """Blank inputs and late release times after the forecast don't matter."""
    history, plan, year = _data()
    answer = _ROUTES[route](history)
    pd.testing.assert_frame_equal(answer(year), answer(plan))


@pytest.mark.parametrize("horizon", [3, (1, 3)])
@pytest.mark.parametrize("labels", [False, True])
def test_later_rows_are_ignored_in_polars(horizon, labels):
    pl = pytest.importorskip("polars")
    names = {0.0: "none", 1.0: "sale"} if labels else {0.0: 0.0, 1.0: 1.0}
    history, plan, year = (
        pl.from_pandas(part.assign(promo=part["promo"].map(names)))
        for part in _data()
    )
    if horizon == (1, 3):
        second = pl.col("ds") == _LAST + pd.Timedelta(2, "D")
        plan, year = plan.filter(~second), year.filter(~second)
    options = {"horizon": horizon, "known": ["promo"]}
    if labels:
        options["categorical"] = ["promo"]
        model = forecast.fit_categorical_polars(history, **options)
    else:
        model = forecast.fit_polars(history, **options)
    assert model.predict(year).equals(model.predict(plan))


def _change(rows, column, value):
    changed = rows.copy()
    changed.loc[changed["ds"] == _LAST + pd.Timedelta(2, "D"), column] = value
    return changed


@pytest.mark.parametrize(
    "spoil, message",
    [
        (
            lambda rows: _change(rows, "ds", _LAST + pd.Timedelta(30, "h")),
            "Not a forecast date: a on 2025-03-02 06:00:00, b on 2025-03-02 "
            "06:00:00. The forecast runs from 2025-03-02 to 2025-03-04.*No "
            "row for a on 2025-03-03, b on 2025-03-03",
        ),
        (
            lambda rows: _change(rows, "unique_id", "c"),
            "No forecast for series c",
        ),
        (
            lambda rows: _change(rows, "ds", _LAST + pd.Timedelta(1, "D")),
            "More than one row for a on 2025-03-02, b on 2025-03-02",
        ),
        (
            lambda rows: rows[rows["ds"] != _LAST + pd.Timedelta(2, "D")],
            "No row for a on 2025-03-03, b on 2025-03-03",
        ),
    ],
)
def test_other_wrong_rows_stop_the_forecast(spoil, message):
    """A longer plan with another mistake is refused for that mistake."""
    history, _, year = _data()
    model = _regression(history)
    with pytest.raises(ValueError, match=message) as error:
        model.predict(future=spoil(year.fillna({"promo": 0.0})))
    assert "2025-03-05" not in str(error.value)


def test_a_shifted_plan_is_still_recognized():
    """Moving every date leaves the last one after the forecast."""
    history, plan, _ = _data()
    late = plan.assign(ds=plan["ds"] + pd.Timedelta(6, "h"))
    model = _regression(history)
    for check in (
        lambda: model.predict(future=late),
        lambda: model.get_missing_future(late),
        lambda: forecast.missing_future(history, late, **_KNOWN),
    ):
        with pytest.raises(ValueError, match="6 hours later than needed"):
            check()
