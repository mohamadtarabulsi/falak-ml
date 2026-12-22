# SPDX-License-Identifier: SUL-1.0
"""What the report of an automatic forecast says about its numbers."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import auto


def _run(data, horizon, **change):
    quick = {"preset": None, "models": ["seasonal"], "trust": "none"}
    return auto(
        data,
        horizon,
        quality="fast",
        pretrained=False,
        change={**quick, **change},
    )


def _words(result):
    """Joins the wrapped lines of the report."""
    return " ".join(str(result).split())


def _monthly(step):
    """A yearly pattern on a straight line, 60 months long."""
    dates = pd.date_range("2021-01-01", periods=60, freq="MS")
    noise = np.random.default_rng(0).normal(size=60)
    wave = 100 * np.sin(np.arange(60) * 2 * np.pi / 12)
    sales = 2000 + step * np.arange(60) + wave + noise
    return pd.DataFrame({"Month": dates, "Sales": sales})


@pytest.mark.parametrize(
    ("step", "side", "where"), [(10, "low", "above"), (-10, "high", "below")]
)
def test_a_forecast_that_leans_stays_in_its_range_and_says_so(
    step, side, where
):
    # Last year again misses the growth of twelve months every time.
    result = _run(_monthly(step), 3)
    table = result.forecast
    inside = table["forecast"].between(table["low"], table["high"])
    assert inside.all()
    truth = 2000 + step * np.arange(60, 63)
    truth = truth + 100 * np.sin(np.arange(60, 63) * 2 * np.pi / 12)
    assert np.logical_and(table["low"] < truth, truth < table["high"]).all()
    count = 3 * result.settings.calibration_windows
    text = _words(result)
    assert f"{count} of {count} past forecasts were too {side}, by 1" in text
    assert f"real values are more likely {where} the forecast" in text


def test_a_forecast_without_a_lean_has_no_such_line():
    result = _run(_monthly(0), 3)
    table = result.forecast
    assert (table["low"] < table["forecast"]).all()
    assert (table["forecast"] < table["high"]).all()
    assert "past forecasts were too" not in _words(result)
