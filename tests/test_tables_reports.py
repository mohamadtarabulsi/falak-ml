# SPDX-License-Identifier: SUL-1.0
"""Checks what the report of a table says about its score."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.tables import _answers
from falak_ml.tables import _lineup
from falak_ml.tables import _reports


def _verdict(strength, seed, classes, count=200):
    """Trains on an input that explains a part of the answer, or nothing."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(count, 3)), columns=list("abc"))
    signal = strength * frame["a"]
    if classes:
        chance = 1 / (1 + np.exp(-2 * signal))
        frame["y"] = np.where(rng.random(count) < chance, "yes", "no")
    else:
        frame["y"] = signal + rng.normal(size=count)
    model = tables.TablePredictor("y")
    linear = _lineup.models(classes, "fast")["linear"]
    lines = model.fit(frame, {"it": linear}, n_jobs=1).report().splitlines()
    better = model.leaderboard()["model"].iat[0] == "it"
    advised = lines[2].startswith("Don't use it.")
    assert advised == (" beats always" not in lines[1])
    assert better == ("does not beat" not in lines[1])
    return " beats always" in lines[1], better


def test_noise_does_not_beat_a_guess():
    """In some tables of noise a model is a little better by chance."""
    found = [
        _verdict(0, seed, classes)
        for classes in (True, False)
        for seed in range(10, 20)
    ]
    beats, better = np.sum(found, axis=0)
    assert better >= 3 and beats <= 1


@pytest.mark.parametrize("classes", [True, False])
def test_a_weak_signal_in_many_rows_beats_a_guess(classes):
    """The input explains less than a tenth of the answer."""
    found = [_verdict(0.2, seed, classes, 1500)[0] for seed in range(5)]
    assert all(found)


@pytest.mark.parametrize("metric", _answers.METRICS["binary"])
def test_every_score_of_classes_can_be_clear(metric):
    values = pd.Series(np.resize([0, 0, 0, 1], 200))
    answers = _answers.Answers.prepare(values, "binary", metric)
    actual = values.to_numpy()
    usual = np.tile([0.45, 0.55], (200, 1))
    good = np.where(actual[:, None] == [0, 1], 0.8, 0.2)
    assert _reports.clear(_reports.gain(answers, actual, good, usual))
    assert not _reports.clear(_reports.gain(answers, actual, usual, usual))
    # A single row of the other class says little and must not stop the run.
    actual = np.arange(200) // 199
    assert _reports.clear(_reports.gain(answers, actual, good, usual)) in (
        True,
        False,
    )


def test_large_scores_are_written_in_full():
    """Prices of houses have errors such as 62,430 and not 6.243e+04."""
    rng = np.random.default_rng(0)
    size = rng.normal(120, 30, 200)
    noise = rng.normal(0, 8000, 200)
    frame = pd.DataFrame({"size": size, "price": 2000 * size + noise})
    linear = _lineup.models(False, "fast")["linear"]
    model = tables.TablePredictor("price")
    model.fit(frame, {"it": linear}, n_jobs=1)
    found, usual = model.leaderboard()["rmse"]
    assert (
        f"RMSE {found:,.0f} against {usual:,.0f}." in model.report()
        and "e+" not in model.report()
    )
    answers = _answers.Answers("regression", "rmse")
    told = "RMSE 62,430 without it, 8.5 with it"
    assert _reports.change(answers, 62_430.2, 8.5) == told


@pytest.mark.parametrize(
    "values, asked",
    [
        ([110, 120, 130, 210, 310, 410], True),
        (range(1001, 1013), True),
        # Rooms, prices with cents and incomes are amounts.
        (range(1, 13), False),
        (np.linspace(100.5, 150.5, 12), False),
        (range(20_000, 20_120), False),
    ],
)
def test_numbers_that_may_be_codes_are_pointed_out(values, asked):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=120)})
    frame["Group"] = np.resize(list(values), 120)
    linear = _lineup.models(False, "fast")["linear"]
    model = tables.TablePredictor("Group", task="regression")
    report = model.fit(frame, {"linear": linear}, n_jobs=1).report()
    advice = (
        f"It has only {len(set(values))} different values. If they are codes "
        "and not amounts, write them as words such as G110 and start again."
    )
    assert (f"Predicts Group as a number. {advice}\n" in report) == asked
    assert ("G110" in report) == asked


def test_the_best_of_many_columns_needs_a_larger_gain():
    """Among a hundred columns of noise, five gain 1.65 standard errors."""
    gains = np.random.default_rng(0).normal(size=(4000, 20)).max(axis=1)
    often = np.mean([_reports.clear(gain) for gain in gains])
    fairly = np.mean([_reports.clear(gain, 20) for gain in gains])
    assert often > 0.5
    assert 0.03 < fairly < 0.07
    assert _reports.clear(np.inf, 1000) and not _reports.clear(-np.inf)
