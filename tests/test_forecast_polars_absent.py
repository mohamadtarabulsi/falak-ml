# SPDX-License-Identifier: SUL-1.0
"""Check the warning about series that a Polars fit could not learn from."""

import functools
import warnings

import numpy as np
import pytest
from sklearn import linear_model

from falak_ml import forecast

pl = pytest.importorskip("polars")


def _panel(sizes: dict[str, int], count: int = 24) -> pl.DataFrame:
    """Series of different lengths that end on the same step."""
    return pl.DataFrame(
        [
            {"unique_id": uid, "ds": step, "y": float(step * 7 % 11)}
            for uid, size in sizes.items()
            for step in range(count - size, count)
        ]
    )


def _late() -> pl.DataFrame:
    """Two series. Every value of the short one arrives four steps late."""
    return _panel({"a": 24, "b": 7}).with_columns(
        available_at=pl.col("ds") + 4 * (pl.col("unique_id") == "b")
    )


def _messages(call) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return caught


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_name_the_short_series(strategy):
    """Two lags leave no row for a series with two observations."""
    data = _panel({"long": 24, "short": 2, "three": 3})
    options = {"freq": 1, "lags": (1, 2), "strategy": strategy}
    [found] = _messages(lambda: forecast.fit_polars(data, horizon=3, **options))
    text = str(found.message)
    assert text.startswith("1 of 3 series gave no training rows: 'short'.")
    assert found.filename == __file__
    prepared = forecast.preprocess_polars(data, horizon=3, **options)
    assert len(_messages(prepared.fit)) == 1


def test_a_row_for_any_lead_counts():
    """Judge a series by all leads. Lead seven alone needs a longer history."""
    data = _panel({"long": 24, "short": 8})
    options = {"freq": 1, "lags": (1, 2)}
    fit = forecast.fit_polars
    assert not _messages(lambda: fit(data, horizon=(1, 7), **options))
    [found] = _messages(lambda: fit(data, horizon=(7,), **options))
    assert "1 of 2 series gave no training rows: 'short'." in str(found.message)


def test_many_series():
    """Count all series and name the first five."""
    sizes = {f"s{index}": 2 for index in range(7)}
    data = _panel({"long": 24, **sizes})
    [found] = _messages(
        lambda: forecast.fit_polars(data, horizon=1, freq=1, lags=(1, 2))
    )
    assert "7 of 8 series" in str(found.message)
    assert "'s0', 's1', 's2', 's3', 's4' and 2 more." in str(found.message)


@pytest.mark.parametrize(
    "call",
    [
        forecast.fit_polars,
        functools.partial(forecast.polars_run, windows=2),
        functools.partial(
            forecast.tune_polars,
            models={"a": linear_model.Ridge(), "b": linear_model.Ridge(9)},
            windows=2,
        ),
    ],
)
def test_one_warning_per_call(call):
    """Past folds and candidates stay silent. The final fit speaks once."""
    options = {"horizon": 1, "freq": 1, "lags": (5,)}
    assert not _messages(
        lambda: forecast.polars_cv(_late(), windows=2, **options)
    )
    [found] = _messages(lambda: call(_late(), **options))
    text = str(found.message)
    assert text.startswith("1 of 2 series gave no training rows: 'b'.")
    assert found.filename == __file__


def test_forecasts_are_unchanged():
    """The warning only adds words. The other series still set the model."""
    data = _panel({"long": 24, "short": 2})
    options = {"freq": 1, "horizon": 1, "lags": (1, 2)}
    with pytest.warns(UserWarning, match="'short'"):
        both = forecast.fit_polars(data, **options).predict()
    alone = forecast.fit_polars(
        data.filter(pl.col("unique_id") == "long"), **options
    ).predict()
    np.testing.assert_array_equal(
        both.filter(pl.col("unique_id") == "long")["prediction"],
        alone["prediction"],
    )
