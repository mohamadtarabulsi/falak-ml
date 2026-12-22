# SPDX-License-Identifier: SUL-1.0
"""Messages for the person who waits."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _progress


@pytest.fixture(name="sales")
def _sales():
    dates = pd.date_range("2024-01-01", periods=90)
    noise = np.random.default_rng(0).normal(size=90)
    week = 5 * np.sin(2 * np.pi * np.arange(90) / 7)
    return pd.DataFrame({"date": dates, "sales": 50 + week + noise})


def _auto(data, progress=True, **choices):
    change = {"preset": None, "models": ["ridge", "seasonal"], **choices}
    return forecast.auto(data, 7, change=change, progress=progress)


def test_auto_names_each_stage_and_model(sales, capsys):
    result = _auto(sales)
    shown = capsys.readouterr()
    lines = shown.err.splitlines()

    assert shown.out == ""
    assert lines[0] == "Reading the table"
    assert lines[1] == "Testing 2 models on past dates"
    assert lines[2].startswith("  1 of 2  ridge, ")
    assert lines[3].startswith("  2 of 2  seasonal, ")
    assert any(line.startswith("Measuring the range") for line in lines)
    assert any(line.startswith("Training ") for line in lines)
    assert lines[-1] == "Checking the result"
    assert len(result.forecast) == 7


def test_full_report_says_that_it_trains_again(sales, capsys):
    _auto(sales, trust="full")
    lines = capsys.readouterr().err.splitlines()
    place = lines.index("Checking the result")

    assert lines[place + 1 :] == ["Training again on answers in random order"]


def test_input_trials_take_one_line(sales, capsys):
    rng = np.random.default_rng(1)
    _auto(sales.assign(visits=rng.normal(size=90)))
    lines = capsys.readouterr().err.splitlines()

    assert lines[1] == "Finding out which of the other columns help"
    assert lines[2] == "Testing 2 models on past dates"


def test_progress_can_be_silent_and_changes_nothing(sales, capsys):
    quiet = _auto(sales, progress=False)
    assert capsys.readouterr().err == ""
    again = forecast.advanced(sales, quiet.settings, progress=False)
    assert capsys.readouterr().err == ""
    loud = forecast.advanced(sales, quiet.settings)
    assert capsys.readouterr().err.startswith("Reading the table\nTesting")
    pd.testing.assert_frame_equal(quiet.forecast, loud.forecast)
    pd.testing.assert_frame_equal(again.forecast, loud.forecast)


def test_a_function_can_receive_the_messages(sales, capsys):
    heard = []
    quiet = _auto(sales, progress=heard.append)
    assert heard[:2] == ["Reading the table", "Testing 2 models on past dates"]
    assert heard[2].startswith("  1 of 2  ridge, ")
    heard.clear()
    forecast.advanced(sales, quiet.settings, progress=heard.append)
    assert heard[-1] == "Checking the result"
    assert capsys.readouterr().err == ""


def test_predictor_stays_silent(sales, capsys):
    data = sales.rename(columns={"date": "ds", "sales": "y"})
    forecast.Predictor(7).fit(data.assign(unique_id="a"), preset="fast")
    assert capsys.readouterr().err == ""


def test_a_loop_inside_a_loop_is_silent(capsys):
    seen = []
    with _progress.shown():
        for name, model in _progress.each({"a": 1, "b": 2}, "refit_seconds"):
            seen += [(name, model)]
            seen += _progress.each({"c": 3}, "validation_seconds")
        _progress.say("end")
    _progress.say("not shown")

    assert seen == [("a", 1), ("c", 3), ("b", 2), ("c", 3)]
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "Training 2 models on all rows"
    assert [line.split(",")[0] for line in lines[1:]] == [
        "  1 of 2  a",
        "  2 of 2  b",
        "end",
    ]


def test_messages_return_after_an_early_stop(capsys):
    with _progress.shown():
        for _ in _progress.each({"a": 1, "b": 2}, "refit_seconds"):
            break
        _progress.say("end")
    assert capsys.readouterr().err.splitlines()[-1] == "end"


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.04, "0.0 s"),
        (59.94, "59.9 s"),
        (60, "1 min 0 s"),
        (134, "2 min 14 s"),
    ],
)
def test_times_are_short(seconds, text):
    assert _progress._took(seconds) == text  # pylint: disable=protected-access
