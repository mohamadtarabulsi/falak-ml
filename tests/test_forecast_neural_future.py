# SPDX-License-Identifier: SUL-1.0
"""Future dates and inputs that a network reads for one forecast."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")

_ROLES = {"known": ["promo"], "past": ["stock"], "static": ["size"]}
_BLOCK = 7


def _history():
    """Two stores, one of which stopped reporting two days earlier."""
    dates = pd.date_range("2024-01-01", periods=40)
    step = np.arange(77)
    return pd.DataFrame(
        {
            "unique_id": ["a"] * 40 + ["b"] * 37,
            "ds": [*dates, *dates[1:-2]],
            "y": 10 + step % 7 + 3 * (step % 5 == 0),
            "promo": step % 5 == 0,
            "known_at": "2023-12-01",
            "stock": step % 4,
            "size": [1.0] * 40 + [2.0] * 37,
        }
    )


def _dates_only():
    """Both stores on the same dates, without any input column."""
    data = _history()
    same = data["ds"].between("2024-01-02", "2024-02-07")
    return data.loc[same, ["unique_id", "ds", "y"]]


def _recipe(name="tsmixer", **kwargs):
    settings = {"context": 8, "block_size": _BLOCK, "hidden_size": 8}
    settings["conditional"] = name == "tsmixer"
    return forecast.neural(name, epochs=2, **(settings | kwargs))


def _plan(model, data, horizon):
    plan = model.future_frame(data, horizon=horizon)
    return plan.assign(promo=plan["ds"].dt.day % 2 == 0, known_at="2024-02-01")


def _first(table, count):
    return table.groupby("unique_id").head(count).reset_index(drop=True)


@pytest.mark.parametrize("aligned", [True, False])
def test_first_days_equal_those_of_the_whole_block(aligned):
    """A plan through the block counts, also after a bridge of two days."""
    data = _history()
    if aligned:
        data = data[data["ds"] < "2024-02-08"]
    model = _recipe().fit(data, **_ROLES)
    plan = _plan(model, data, _BLOCK)
    whole = model.predict(data, horizon=_BLOCK, future=plan)
    first = model.predict(data, horizon=3, future=plan)
    if aligned:
        pd.testing.assert_frame_equal(first, _first(whole, 3))
    else:
        # The block of b ends two days earlier than the plan.
        a = first["unique_id"] == "a"
        pd.testing.assert_frame_equal(first[a], _first(whole, 3).iloc[:3])
        last = data["ds"].max()
        nudged = plan.copy()
        nudged.loc[plan["ds"] > last + pd.Timedelta(5, "D"), "promo"] ^= True
        again = model.predict(data, horizon=3, future=nudged)
        pd.testing.assert_frame_equal(again[~a], first[~a])
        assert not again[a].equals(first[a])
    short = model.predict(data, horizon=3, future=_plan(model, data, 3))
    assert not np.allclose(short["prediction"], first["prediction"])


def test_dates_alone_complete_the_block():
    """Nothing has to be supplied when the calendar is the only input."""
    data = _dates_only()
    model = _recipe(likelihood="quantile").fit(data)
    for horizon in (9, 12):
        for predict in (model.predict, model.predict_quantiles):
            whole = predict(data, horizon=2 * _BLOCK)
            levels = len(model.recipe.quantile_levels)
            size = horizon * (1 if predict == model.predict else levels)
            pd.testing.assert_frame_equal(
                predict(data, horizon=horizon), _first(whole, size)
            )
        # A list of dates is accepted as well, and changes nothing.
        dates = model.future_frame(data, horizon=2 * _BLOCK)
        pd.testing.assert_frame_equal(
            model.predict(data, horizon=horizon, future=dates),
            model.predict(data, horizon=horizon),
        )
        inputs = model.prediction_dataset(data, horizon=horizon)
        pd.testing.assert_frame_equal(
            model.predict_from_dataset(inputs),
            model.predict(data, horizon=horizon),
        )
        run = forecast.predict(data, {"net": model}, horizon=horizon)
        np.testing.assert_allclose(
            run.prediction, model.predict(data, horizon=horizon).prediction
        )
    recipe = _recipe()
    trained = [
        forecast.predict(data, {"net": recipe}, horizon=h) for h in (3, _BLOCK)
    ]
    np.testing.assert_allclose(
        trained[0].prediction, _first(trained[1], 3).prediction
    )


@pytest.mark.parametrize("name", ["tft", "deepar", "tide"])
def test_other_networks_ignore_the_rest_of_the_plan(name):
    """Later rows change neither a point forecast nor a random path."""
    data = _history()
    likelihood = "gaussian" if name == "deepar" else "quantile"
    model = _recipe(name, likelihood=likelihood).fit(data, **_ROLES)
    long, short = _plan(model, data, _BLOCK), _plan(model, data, 3)
    for predict in (model.predict, model.predict_samples):
        pd.testing.assert_frame_equal(
            predict(data, horizon=3, future=long),
            predict(data, horizon=3, future=short),
        )


def test_a_plan_that_ends_elsewhere():
    """Rows after the block don't count, nor does a part of its rest."""
    data = _history()
    model = _recipe().fit(data, **_ROLES)
    whole = model.predict(data, horizon=3, future=_plan(model, data, _BLOCK))
    short = model.predict(data, horizon=3, future=_plan(model, data, 3))
    assert not np.allclose(whole["prediction"], short["prediction"])
    for length, expected in ((_BLOCK + 1, whole), (_BLOCK - 1, short)):
        plan = _plan(model, data, length)
        pd.testing.assert_frame_equal(
            model.predict(data, horizon=3, future=plan), expected
        )


def test_the_rest_of_the_block_is_checked():
    """The message names the date that is absent or came too late."""
    data = _history()
    model = _recipe().fit(data, **_ROLES)
    plan = _plan(model, data, _BLOCK)
    with pytest.raises(ValueError, match="No row for a on 2024-02-15"):
        model.predict(data, horizon=3, future=plan[plan["ds"].dt.day != 15])
    plan.loc[plan["ds"] == "2024-02-15", "known_at"] = "2024-02-10"
    with pytest.raises(ValueError, match="2024-02-15"):
        model.predict(data, horizon=3, future=plan)


def test_calibration_repeats_the_blocks_of_the_forecast(monkeypatch):
    # pylint: disable=import-outside-toplevel
    """Earlier forecasts see the dates that the final forecast sees."""
    from falak_ml.forecast import _neural_backend as backend

    data = _dates_only()
    model = _recipe(likelihood="gaussian").fit(data[data["ds"] < "2024-02-01"])
    lengths = []
    original = backend._inputs  # pylint: disable=protected-access

    def record(recipe, network, past, known):
        lengths.append(known.shape[1] - past.shape[1])
        return original(recipe, network, past, known)

    monkeypatch.setattr(backend, "_inputs", record)
    law = forecast.neural_samples(model, num_samples=5, calibration_windows=2)
    forecast.probabilistic(data, {"law": law}, horizon=3)
    assert set(lengths) == {_BLOCK}


def test_a_calendar_that_ends_with_the_horizon():
    """A trading calendar need not list the sessions of the whole block."""
    sessions = pd.bdate_range("2024-01-01", periods=33)
    calendar = forecast.trading_calendar(sessions)
    data = pd.DataFrame({"ds": sessions[:30], "y": np.arange(30) % 5.0})
    model = _recipe().fit(data, freq=calendar)
    result = model.predict(data, horizon=3)
    assert result["ds"].tolist() == sessions[30:].tolist()
