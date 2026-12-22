# SPDX-License-Identifier: SUL-1.0
"""Checks tables whose rows were known one after the other."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import tables
from falak_ml.tables import _folds

_LINEAR = {"linear": linear_model.LinearRegression()}


def _orders(count: int = 240) -> pd.DataFrame:
    """Costs follow the calls, the other way round on the latest days."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2023-01-01", periods=count, freq="3D")
    calls = rng.normal(5, 2, count).round(1)
    sign = np.where(np.arange(count) < 200, 1, -1)
    cost = 10 * calls * sign + rng.normal(0, 2, count)
    frame = pd.DataFrame({"day": days, "calls": calls, "cost": cost.round(1)})
    return frame.sample(frac=1, random_state=0, ignore_index=True)


@pytest.mark.parametrize("form", ["%Y-%m-%d", "%m/%d/%Y", "%d.%m.%Y"])
def test_dates_in_text_are_put_in_order(form):
    """Letters would put 01/05/2025 before 12/31/2023."""
    frame = _orders()
    written = frame.assign(day=frame["day"].dt.strftime(form))
    models = [
        tables.TablePredictor("cost", time="day").fit(data, _LINEAR, n_jobs=1)
        for data in (frame, written)
    ]
    held = [model.held_out_predictions() for model in models]
    pd.testing.assert_frame_equal(*held)
    last = held[1].loc[held[1]["fold"] == held[1]["fold"].max(), "row"]
    assert frame["day"][last].min() > frame["day"].drop(last).max()
    ranks = models[1].importance(written).set_index("input")["importance"]
    assert ranks["calls"] < 0


@pytest.mark.parametrize("entry", ["unknown", "", None])
def test_a_row_without_a_time_is_named(entry):
    days = pd.Series(["01/05/2024", "13/05/2024"] * 4 + [entry], name="Day")
    wanted = "holds 'unknown', which is no date," if entry else "is blank"
    with pytest.raises(ValueError, match=f"every row. Day {wanted} in 1 row"):
        _folds.split(np.arange(9.0), False, 1, times=days)


def _defects(when, count=240):
    """Heat makes defects, but only on some of the days."""
    rng = np.random.default_rng(5)
    days, heat = np.arange(count), rng.normal(50, 10, count)
    found = np.where(when(days) & (heat > 52), "yes", "no")
    return pd.DataFrame({"day": days, "heat": heat, "defect": found})


def _fast(frame, target):
    """Trains the quick models, tested on later rows."""
    model = tables.TablePredictor(target, time="day")
    return model.fit(frame, preset="fast", n_jobs=1)


def test_answers_may_all_be_equal_later_on():
    """A machine was repaired after a month, or a cost went away."""
    frame = _defects(lambda days: days < 30)
    model = _fast(frame, "defect")
    ranks = model.importance(frame).set_index("input")["importance"]
    assert ranks["heat"] > 0
    paid = frame.assign(cost=frame["heat"].where(frame["day"] < 30, 0.0))
    model = tables.TablePredictor("cost", time="day")
    model.fit(paid.drop(columns="defect"), _LINEAR, n_jobs=1)
    assert model.importance(paid)["input"].tolist() == ["heat"]


def test_an_answer_that_starts_later_is_tested_once_it_is_known():
    """Without any defect in training, no model can learn what makes one."""
    frame = _defects(lambda days: days > 100)
    model = _fast(frame, "defect")
    assert "Models left out" not in model.report()
    held = model.held_out_predictions()
    first = frame["day"][frame["defect"] == "yes"].min()
    assert held["row"].min() > first and held["row"].max() == 239
    board = model.leaderboard().set_index("model")["log_loss"]
    assert board["linear"] < 0.6 * board["average"]


def test_too_late_an_answer_is_explained():
    frame = _defects(lambda days: days > 215)
    with pytest.raises(
        ValueError, match="by day, all answers are the same.*Leave out"
    ):
        _fast(frame, "defect")
