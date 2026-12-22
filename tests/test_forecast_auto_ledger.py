# SPDX-License-Identifier: SUL-1.0
"""Automatic forecasts of a list that only holds the days with a sale."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import advanced, auto, clean_data
from falak_ml.forecast import _auto_dates

_QUICK = {
    "preset": None,
    "models": ["croston_sba"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 4,
}
_HINT = " If a missing row means that nothing was sold, set empty to 0"


@pytest.fixture(name="ledger", scope="module")
def fixture_ledger():
    """Rows of the days on which a product sold, less than one unit a day."""
    rng = np.random.default_rng(2)
    dates = pd.date_range("2026-01-01", periods=300)
    parts = [
        pd.DataFrame({"Date": dates, "Product": name, "Units": units})
        for name, units in zip("XYZ", rng.poisson(0.4, (3, 300)))
    ]
    every = pd.concat(parts)
    return every[every["Units"] > 0], every.groupby("Product")["Units"].mean()


def _run(data, **change):
    return auto(
        data,
        "1 week",
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )


def _words(result):
    return " ".join(str(result).split())


def test_empty_alone_gives_the_level_of_all_days(ledger):
    sold, truth = ledger
    result = _run(sold, empty=0)
    assert result.settings.empty == 0 and result.settings.combine is None
    found = result.forecast.groupby("Product")["forecast"].mean()
    np.testing.assert_allclose(found, truth, rtol=0.4)
    assert _HINT not in _words(result)
    again = advanced(sold, result.settings)
    pd.testing.assert_frame_equal(again.forecast, result.forecast)


def test_the_report_says_what_to_do_about_a_list_of_sales(ledger):
    text = _words(_run(ledger[0]))
    missing = text.partition("Please check - ")[2]
    assert " days in 3 series have no value, " in missing
    assert f"{_HINT} Next:" in missing


@pytest.mark.parametrize(
    ("share", "amount", "hint"),
    [(0.4, True, True), (0.4, False, False), (0.2, True, False)],
)
def test_the_hint_needs_many_gaps_in_an_amount(share, amount, hint):
    dates = pd.date_range("2026-01-01", periods=100)
    kept = np.random.default_rng(0).permutation(100) >= 100 * share
    kept[[0, -1]] = True
    rows = pd.DataFrame({"unique_id": "A", "ds": dates[kept], "y": 5.0})
    clean = clean_data(rows, freq="D")
    (line,) = _auto_dates.absent(clean, None, amount)
    assert (
        line.endswith(f"{100 - kept.sum()} of 100 days have no value") != hint
    )
    assert line.endswith(_HINT) == hint


def test_temperatures_get_no_hint_about_sales():
    dates = pd.date_range("2026-01-01", periods=200)
    values = 20 + np.random.default_rng(0).normal(size=200)
    rows = pd.DataFrame({"Date": dates, "Temperature": values})
    kept = np.random.default_rng(1).random(200) > 0.4
    text = _words(_run(rows[kept], models=["seasonal"]))
    assert " days have no value Next:" in text
