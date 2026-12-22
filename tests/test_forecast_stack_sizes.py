# SPDX-License-Identifier: SUL-1.0
"""Checks that series of different size count alike in a point stack."""

# The final fit is checked against a plain regression.
# pylint: disable=protected-access

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast

_MODELS = {
    "drift": forecast.model("drift"),
    "weekly": forecast.model("seasonal", period=7),
}


def _panel(**factors):
    """Independent weekly patterns around zero, each times its own factor."""
    parts = []
    for name, factor in factors.items():
        rng = np.random.default_rng(ord(name))
        season = np.tile(rng.normal(size=7), 10)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": pd.date_range("2024-01-01", periods=70),
                    "y": factor * (season + rng.normal(scale=0.3, size=70)),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _run(data, models=None):
    return forecast.run(
        data, models or _MODELS, horizon=2, windows=12, step=2, level=None
    )


def _by_series(frame):
    return {
        name: rows.prediction.to_numpy()
        for name, rows in frame.groupby("unique_id")
    }


@pytest.mark.parametrize("by", [("horizon",), ()])
def test_units_of_one_series_do_not_move_the_others(by):
    base = forecast.stack(_run(_panel(a=1, b=1, c=1)), by=by, tested=False)
    grown = forecast.stack(
        _run(_panel(a=1, b=5000, c=0.01)), by=by, tested=False
    )
    for part in ("backtest", "future"):
        before = _by_series(getattr(base, part))
        after = _by_series(getattr(grown, part))
        np.testing.assert_allclose(after["a"], before["a"], rtol=1e-6)
        np.testing.assert_allclose(after["b"] / 5000, before["b"], rtol=1e-6)
        np.testing.assert_allclose(after["c"] / 0.01, before["c"], rtol=1e-6)


def test_matches_a_regression_on_divided_series():
    run = _run(_panel(a=1, b=300))
    result = forecast.stack(
        run, estimator=linear_model.LinearRegression(), tested=False
    )

    def wide(frame):
        rows = frame[frame.model.isin(_MODELS) & (frame.horizon == 1)]
        keys = ["unique_id", "origin"]
        points = rows.pivot(index=keys, columns="model", values="prediction")
        facts = rows[rows.model == "drift"].set_index(keys).sort_index()
        return points.to_numpy(), facts

    points, facts = wide(run.backtest)
    changes = points - facts[["reference"]].to_numpy()
    errors = facts.actual.to_numpy() - points.mean(axis=1)
    # Twelve rows of the small series come before twelve of the large one.
    size = [
        max(np.abs(changes[part]).mean(), np.abs(errors[part]).mean())
        for part in (slice(12), slice(12, 24))
    ]
    each = np.repeat(size, 12)
    design = np.column_stack([changes / each[:, None], np.ones(24)])
    slopes = np.linalg.lstsq(design, errors / each)[0]
    points, facts = wide(run.future)
    changes = points - facts[["reference"]].to_numpy()
    expected = (
        points.mean(axis=1)
        + changes @ slopes[:2]
        + slopes[2] * (np.array(size))
    )
    actual = result.future[result.future.horizon == 1].prediction
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


def test_later_outcomes_do_not_change_an_earlier_size():
    data = _panel(a=1, b=1)
    changed = data.copy()
    last = data.ds >= data.ds.max() - pd.Timedelta(3, "D")
    changed.loc[last & (data.unique_id == "b"), "y"] *= 1e6
    before = forecast.stack(_run(data), tested=False).backtest
    after = forecast.stack(_run(changed), tested=False).backtest
    known = before.origin <= data.ds[last].min()
    assert known.sum() == 44
    np.testing.assert_array_equal(
        after.prediction[known], before.prediction[known]
    )


def test_a_series_without_errors_does_not_hide_the_others():
    def offset(history, future, *, freq):
        assert freq == "D"
        start = future.unique_id.map(history.groupby("unique_id").y.last())
        lead = (future.ds - history.ds.max()).dt.days
        # The line grows by one a day. The other series misses by one.
        return future.assign(prediction=start + lead)

    def twice(history, future, *, freq):
        rows = offset(history, future, freq=freq)
        noise = rows.unique_id.eq("b") * rows.ds.dt.day % 3
        return rows.assign(prediction=rows.prediction + 2 * noise)

    days = pd.date_range("2024-01-01", periods=40)
    line = pd.DataFrame({"unique_id": "a", "ds": days, "y": np.arange(40.0)})
    flat = line.assign(unique_id="b", y=0.0)
    run = _run(pd.concat([line, flat]), {"one": offset, "two": twice})
    result = forecast.stack(
        run, estimator=linear_model.LinearRegression(), tested=False
    )
    futures = _by_series(result.future)
    np.testing.assert_allclose(futures["a"], [40.0, 41.0])
    np.testing.assert_allclose(futures["b"], 0.0, atol=1e-9)


def test_a_series_that_never_moved_keeps_the_average():
    data = pd.concat([_panel(a=100), _panel(b=1).assign(y=5.0)])
    data.loc[data.unique_id == "a", "y"] += np.arange(70.0) ** 2
    future = _by_series(forecast.stack(_run(data), tested=False).future)
    np.testing.assert_allclose(future["b"], 5.0, rtol=1e-12)
    plain = _by_series(_run(data).future.query("model == 'ensemble'"))
    assert np.abs(future["a"] - plain["a"]).min() > 1


def test_roundoff_on_a_constant_series_does_not_reach_the_others():
    def rounded(history, future, *, freq):
        rows = _MODELS["drift"](history, future, freq=freq)
        steps = 1 + rows.ds.dt.day % 5
        noise = np.where(rows.unique_id == "b", steps * 2.0**-52, 0)
        return rows.assign(prediction=rows.prediction * (1 + noise))

    data = _panel(a=1, b=1, c=30)
    data.loc[data.unique_id == "b", "y"] = 0.3
    weekly = _MODELS["weekly"]
    exact = _run(data, {"one": _MODELS["drift"], "two": weekly})
    noisy = _run(data, {"one": rounded, "two": weekly})
    futures = [
        _by_series(forecast.stack(run, tested=False).future)
        for run in (exact, noisy)
    ]
    for name in "abc":
        np.testing.assert_allclose(*(f[name] for f in futures), rtol=1e-9)


def test_new_series_use_the_size_of_their_own_forecasts():
    run = _run(_panel(a=1, b=40))
    result = forecast.stack(run, tested=False)

    def renamed(factor):
        rows = run.future[run.future.unique_id == "a"].assign(unique_id="new")
        rows[["prediction", "reference"]] *= factor
        return result.apply(rows).prediction.to_numpy()

    np.testing.assert_allclose(renamed(1e4), renamed(1) * 1e4, rtol=1e-9)


def test_fits_without_sizes_forecast_in_the_original_units():
    run = _run(_panel(a=1, b=40))
    result = forecast.stack(run, tested=False)
    plain = {key: fit.estimator for key, fit in result._final.items()}
    older = dataclasses.replace(result, _final=plain).apply(run.future)
    rows = run.future[run.future.model.isin(_MODELS)]
    for lead, fit in plain.items():
        part = rows[rows.horizon == lead[0]]
        points = part.pivot(
            index="unique_id", columns="model", values="prediction"
        )
        reference = part.drop_duplicates("unique_id").reference.to_numpy()
        expected = points.mean(axis=1) + fit.predict(
            points.to_numpy() - reference[:, None]
        )
        actual = older[older.horizon == lead[0]].prediction
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
