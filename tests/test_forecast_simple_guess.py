# SPDX-License-Identifier: SUL-1.0
"""How reports name the simple guess that a forecast is compared with."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_report
from falak_ml.forecast import _plain_words
from falak_ml.forecast import _predictor_presets as presets


@pytest.mark.parametrize(
    ("freq", "words"),
    [
        ("D", "last week"),
        ("B", "last week"),
        ("W-SUN", "the last value"),
        ("h", "yesterday"),
        ("2h", "yesterday"),
        ("6h", "yesterday"),
        ("30min", "yesterday"),
        ("MS", "last year"),
        ("ME", "last year"),
        ("QS-JAN", "last year"),
        ("SMS", "last year"),
    ],
)
def test_the_season_of_a_calendar_has_a_name(freq, words):
    season = presets.season("SME" if freq == "SMS" else freq)
    assert _plain_words.season_ago(season, freq) == words


def test_a_season_of_your_own_is_counted():
    assert _plain_words.season_ago(52, "W-SUN") == "last year"
    ago = "the value from 14 days before"
    assert _plain_words.season_ago(14, "D") == ago
    ago = "the value from 7 periods before"
    assert _plain_words.season_ago(7, 1) == ago


def _table(freq, count):
    """A pattern that repeats each season, with noise."""
    season = presets.season(freq)
    wave = 100 + 30 * np.sin(np.arange(count) * 2 * np.pi / season)
    sales = wave + np.random.default_rng(0).normal(0, 5, count)
    dates = pd.date_range("2020-01-01", periods=count, freq=freq)
    return pd.DataFrame({"Date": dates, "Sales": sales.round(2)})


@pytest.mark.parametrize(
    ("freq", "words"), [("D", "last week"), ("MS", "last year")]
)
def test_every_report_calls_the_guess_the_same(freq, words):
    data = _table(freq, 150)
    change = {"preset": None, "models": ["seasonal", "ridge"]}
    change |= {"windows": 4, "calibration_windows": 4}
    result = forecast.auto(data, 3, pretrained=False, change=change)
    text = " ".join(str(result).split())
    assert f"less than repeating {words}." in text
    assert f"Beats repeating {words}: Its mae is" in str(result.trust)
    mixed = result.predictor.weights
    line = _auto_report._mix(result)  # pylint: disable=protected-access
    assert ("seasonal" in mixed) == (f"seasonal ({words} again)" in line)
    past = data.assign(Plan=data["Sales"].rolling(3).mean())[3:]
    checked = forecast.check_forecasts(past, forecast="Plan", actual="Sales")
    assert f"Beats repeating {words}: The errors" in checked.report()
    judged = forecast.can_predict(data, 3, times=False).report()
    assert f"better than repeating {words}" in judged
    for report in (text, str(result.trust), checked.report(), judged):
        assert "season" not in report.replace("seasonal", "")
