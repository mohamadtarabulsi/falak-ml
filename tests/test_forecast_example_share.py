# SPDX-License-Identifier: SUL-1.0
"""Models that would learn from almost none of the past rows."""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_DAY = pd.Timedelta(1, "D")
_START = pd.Timestamp("2025-04-11")


def _sales(days: int = 100) -> pd.DataFrame:
    """Sales of one store that arrive at 6:00 two days after their day."""
    dates = pd.date_range(end=_START - _DAY, periods=days)
    noise = np.random.default_rng(1).normal(size=days)
    return pd.DataFrame(
        {
            "ds": dates,
            "y": 50 + 3 * (dates.day_of_week == 5) + noise,
            "available_at": dates + pd.Timedelta(54, "h"),
        }
    )


def _fit(frame: pd.DataFrame, **options):
    recipe = forecast.regression(lags=(1, 7), windows=(), ewm=())
    return forecast.fit_delayed(frame, recipe, origin=_START, **options)


def _early(frame: pd.DataFrame, rows: int) -> pd.DataFrame:
    """Lets the newest sales arrive in time for the forecast."""
    late = frame["ds"] >= _START - rows * _DAY
    soon = frame["ds"] + pd.Timedelta(20, "h")
    return frame.assign(available_at=frame["available_at"].mask(late, soon))


def test_unusually_early_sales_are_explained() -> None:
    """No past date had its sales as early as the newest ones."""
    frame = _early(_sales(), rows=2)
    with pytest.raises(ValueError, match="No training examples for") as error:
        _fit(frame, horizon=2)
    assert "available_at" in str(error.value)
    assert "usual delay" in str(error.value)
    # The usual delay for every row is what the message asks for.
    assert len(_fit(_sales(), horizon=2).predict()) == 2


def test_few_usable_rows_raise_a_warning() -> None:
    """Five early days among a hundred are a poor model, not an error."""
    frame = _early(_sales(), rows=5)
    with pytest.warns(UserWarning, match="fewer than one in ten") as caught:
        _fit(frame, horizon=2)
    assert "available_at" in str(caught[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _fit(_sales(), horizon=2)


def test_measured_inputs_are_explained() -> None:
    """Weather measured after each day says nothing about forecasts of it."""
    frame = _sales().drop(columns="available_at")
    frame["temp"] = np.arange(len(frame)) % 9.0
    frame["known_at"] = frame["ds"] + pd.Timedelta(5, "h")
    recipe = forecast.regression(lags=(1, 7), windows=(), ewm=())
    with pytest.raises(ValueError, match="No training examples for") as error:
        forecast.fit_regression(frame, recipe, known=["temp"], horizon=2)
    assert "known_at falls on or after" in str(error.value)
    assert "origin, the date itself. See docs/published" in str(error.value)
    # A plan from the evening before is too late for the second day only.
    frame["known_at"] = frame["ds"] - pd.Timedelta(5, "h")
    recipe = dataclasses.replace(recipe, strategy="direct")
    with pytest.raises(ValueError, match="lead 2.* 1 period before the date"):
        forecast.fit_regression(frame, recipe, known=["temp"], horizon=2)
    frame["known_at"] = frame["ds"] + pd.Timedelta(5, "h")
    frame.loc[95:, "known_at"] = frame["ds"].min()
    with pytest.warns(UserWarning, match="fewer than one in ten"):
        forecast.fit_regression(frame, recipe, known=["temp"], horizon=2)
    # The guide says to declare measured values as known from the start.
    frame["known_at"] = frame["ds"].min()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forecast.fit_regression(frame, recipe, known=["temp"], horizon=2)


@pytest.mark.parametrize(
    ("strategy", "delay", "horizon", "days", "origin"),
    [
        ("direct", 30, 1, 0, "the date itself"),
        ("direct", 54, 2, -1, "1 period before the date"),
        ("recursive", 30, 2, 1, "1 period after the date"),
        ("recursive", 78, 2, 3, "3 periods after the date"),
    ],
)
def test_late_sales_move_the_origin(
    strategy: str, delay: int, horizon: int, days: int, origin: str
) -> None:
    """The message names the start that known_at really has to precede."""
    frame = _sales()
    frame["available_at"] = frame["ds"] + pd.Timedelta(delay, "h")
    frame["temp"] = np.arange(len(frame)) % 9.0
    frame["known_at"] = frame["ds"] + days * _DAY
    recipe = forecast.regression(
        lags=(1, 7), windows=(), ewm=(), strategy=strategy
    )
    options = dict(origin=_START, known=["temp"], horizon=horizon)
    with pytest.raises(ValueError, match="No training examples") as error:
        forecast.fit_delayed(frame, recipe, **options)
    assert f"forecast origin, {origin}. See" in str(error.value)
    frame["known_at"] -= pd.Timedelta(1, "ns")
    forecast.fit_delayed(frame, recipe, **options)


def test_short_history_is_explained() -> None:
    """Three rows can't fill a lag of a week."""
    frame = _sales(9).drop(columns="available_at")
    recipe = forecast.regression(
        lags=(1, 7), windows=(), ewm=(), strategy="direct"
    )
    with pytest.raises(ValueError, match="No training examples for") as error:
        forecast.fit_regression(frame, recipe, horizon=4)
    assert "longer history" in str(error.value)
