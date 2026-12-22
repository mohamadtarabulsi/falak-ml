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
