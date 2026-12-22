# SPDX-License-Identifier: SUL-1.0
"""Checks of a finished SurvivalPredictor must catch planted faults."""

import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import checks
from falak_ml import survival
from falak_ml.survival import _curves
from falak_ml.survival import _scores


def _machines(count: int, seed: int) -> pd.DataFrame:
    """Draws machines that fail sooner the more they are used."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "hours": rng.uniform(0, 10, count).round(1),
            "site": rng.choice(["north", "south"], count),
        }
    )
    lasts = 40 * np.exp(-0.25 * frame["hours"]) * rng.weibull(1.5, count)
    seen = rng.uniform(5, 40, count)
    frame["weeks"] = np.minimum(lasts, seen)
    frame["failed"] = lasts <= seen
    return frame


@pytest.fixture(name="fitted", scope="module")
def _fitted() -> survival.SurvivalPredictor:
    predictor = survival.SurvivalPredictor("weeks", "failed")
    return predictor.fit(_machines(1500, 0), ["weibull"], n_jobs=1)


def test_a_sound_model_passes_every_check(fitted):
    check = checks.check_model(
        fitted, _machines(800, 1), training=_machines(1500, 0), irrelevant="day"
    )
    assert check.task == "survival" and check.passed
    assert set(check.table["status"]) == {"pass"}
    assert set(check.table["name"]) == set(checks.checks("survival")["name"])


def test_the_score_is_the_integrated_brier_score(fitted):
    rows = _machines(800, 1)
    clock = fitted._clock  # pylint: disable=protected-access
    observed = clock.read(rows)
    times = np.array([5.0, 10.0, 20.0])
    curves = fitted.curve(rows, times).to_numpy().T
    losses = _scores.row_losses(observed, times, curves)
    assert losses.shape == (800,)
    expected = _scores.Outcome(times).loss(observed, curves)
    assert losses.mean() == pytest.approx(expected)
    # Without the inputs the model is worse than the curve of all rows.
    same = np.tile(_curves.kaplan_meier(observed, times), (800, 1))
    turned = fitted.curve(rows.assign(hours=10 - rows["hours"]), times)
    turned = _scores.row_losses(observed, times, turned.to_numpy().T).mean()
    assert losses.mean() < _scores.row_losses(observed, times, same).mean()
    assert turned > _scores.row_losses(observed, times, same).mean()


def test_a_model_of_another_kind_of_machine_fails(fitted):
    rows = _machines(800, 1)
    rows["hours"] = 10 - rows["hours"]
    check = checks.check_model(
        fitted, rows, checks=["baseline", "probabilities"]
    )
    assert check.failures == ["baseline", "probabilities"]


def test_chances_that_became_too_high_are_found(fitted):
    rows = _machines(800, 1)
    rows["weeks"] = np.where(rows["failed"], rows["weeks"] * 1.8, rows["weeks"])
    check = checks.check_model(fitted, rows, checks=["probabilities"])
    assert check.failures == ["probabilities"]
    said, happened = re.findall(r"(\d+)%", check.table["finding"][0])
    assert int(said) > int(happened)


def test_a_group_in_which_nothing_happened_is_no_proof(fitted):
    rows = _machines(1500, 3)
    calm = rows[(rows["hours"] < 0.5) & ~rows["failed"]]
    rows = pd.concat([rows[rows["hours"] > 2], calm])
    check = checks.check_model(fitted, rows, checks=["probabilities"])
    assert check.failures == []


def test_a_site_where_the_model_is_useless_is_named(fitted):
    rows = _machines(1500, 2)
    south = rows["site"] == "south"
    shuffled = np.random.default_rng(0).permutation(rows.loc[south, "hours"])
    rows.loc[south, "hours"] = shuffled
    check = checks.check_model(fitted, rows, checks=["groups"], group="site")
    assert check.failures == ["groups"]
    assert "site south" in check.table["finding"][0]
    assert "site north" not in check.table["finding"][0]


def test_an_input_filled_in_afterwards_is_found():
    def told(count, seed):
        """Adds the date of the repair, known only after a failure."""
        rows = _machines(count, seed)
        return rows.assign(repair=rows["weeks"].where(rows["failed"]))

    predictor = survival.SurvivalPredictor("weeks", "failed")
    with pytest.warns(UserWarning, match="repair"):
        predictor.fit(told(500, 0), ["weibull"], n_jobs=1)
    check = checks.check_model(predictor, told(500, 1), checks=["leaks"])
    assert check.failures == ["leaks"]
    assert "repair" in check.table["finding"][0]


def test_dates_are_counted_up_to_the_end_of_the_new_file():
    def dated(count, seed, first):
        """Turns the weeks into a start and an end date."""
        rows, rng = _machines(count, seed), np.random.default_rng(seed)
        start = pd.Timestamp(first) + pd.to_timedelta(
            rng.integers(0, 200, count), unit="D"
        )
        lasts = 280 * np.exp(-0.25 * rows["hours"]) * rng.weibull(1.5, count)
        end = start + pd.to_timedelta(lasts.round(), unit="D")
        last = pd.Timestamp(first) + pd.Timedelta(300, "D")
        inputs = rows[["hours", "site"]]
        return inputs.assign(start=start, end=end.where(end <= last)), last

    rows, last = dated(1500, 0, "2024-01-01")
    predictor = survival.SurvivalPredictor(start="start", end="end")
    predictor.fit(rows, ["weibull"], n_jobs=1)
    later, last = dated(1500, 1, "2025-01-01")
    assert later["end"].max() <= last
    check = checks.check_model(
        predictor, later, checks=["baseline", "leaks", "probabilities"]
    )
    assert check.passed, check.report()


def test_too_few_rows_are_not_judged(fitted):
    check = checks.check_model(
        fitted, _machines(60, 3), checks=["probabilities"]
    )
    assert check.table["status"].tolist() == ["not checked"]


_WRONG = """
import pandas as pd
from falak_ml import checks
for task in ("survival", "recommend", "groups", "effects"):
    try:
        checks.check_model(None, pd.DataFrame({"age": [31]}), task=task)
    except ValueError as error:
        print(error)
"""


def test_a_model_of_another_kind_is_refused_whatever_was_imported():
    first, second = (
        subprocess.run(
            [sys.executable, "-c", start + _WRONG],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for start in ("", "from falak_ml import survival, recommend, groups")
    )
    lines = first.splitlines()
    assert "need a fitted SurvivalPredictor, not NoneType" in lines[0]
    assert "need a fitted Recommender, not NoneType" in lines[1]
    assert "need a fitted GroupFinder, not NoneType" in lines[2]
    assert "Say what was done" in lines[3]
    assert second == first
