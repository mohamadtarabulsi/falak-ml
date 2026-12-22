# SPDX-License-Identifier: SUL-1.0
"""Tests inventory decisions, paired scoring and release boundaries."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.inventory import inventory_plan, inventory_scores


def _windows():
    dates = pd.date_range("2025-01-01", periods=3)
    return pd.DataFrame(
        {
            "unique_id": "A",
            "model": "rule",
            "ds": dates,
            "origin": dates[0],
            "available_at": dates,
            "horizon": [1, 2, 3],
            "actual": [10, 20, 30],
            "prediction": [12, 16, 25],
        }
    )


def _other():
    frame = _windows().iloc[:2]
    delay = pd.Timedelta(days=8)
    return frame.assign(
        ds=frame.ds + delay,
        origin=frame.origin + delay,
        available_at=frame.available_at + delay,
        unique_id="B",
        prediction=frame.actual,
    )


def _quantiles(frame, levels):
    return pd.concat(
        [frame.assign(quantile=q, prediction=q * 100) for q in levels]
    )


def test_balances_and_independent_costs():
    # Net stock is +2, -2, -7 in successive periods.
    row = inventory_scores(_windows().iloc[::-1]).iloc[0]
    assert row.windows == 1
    assert row.periods == 3
    assert (row.cost, row.shortage, row.surplus) == (11, 9, 2)
    assert row.fill_rate == pytest.approx(0.85)
    assert row.stockout_rate == pytest.approx(2 / 3)
    assert (row.cfe, row.pis) == (7, -7)
    assert row.mean_on_hand == pytest.approx(2 / 3)
    assert row.mean_backlog == 3


def test_repeated_dates_reset_balances_and_check_demand():
    frame = _windows()
    second = frame.iloc[1:].assign(origin=frame.ds[1], horizon=[1, 2])
    both = pd.concat([frame, second])
    result = inventory_scores(both, by=("unique_id", "origin"))
    assert result.pis.tolist() == [-7, -13]
    assert inventory_scores(both).pis.item() == -10
    with pytest.raises(ValueError):
        inventory_scores(pd.concat([frame, second.assign(actual=25)]))


def test_staggered_priorities_and_mixed_distributions():
    point = pd.concat([_windows(), _other()])
    samples = pd.concat(
        [
            point.assign(model="draws", prediction=point.actual, sample=i)
            for i in range(4)
        ]
    )
    quantiles = _quantiles(point.assign(model="levels"), [0.25, 0.75])
    costs = {"A": 3.0, "B": 1 / 3}
    result = inventory_scores(
        point,
        samples,
        quantiles,
        shortage_cost=costs,
        series_weight={"A": 1.0, "B": 3.0},
        baseline="rule",
    ).set_index("model")
    assert result.windows.eq(2).all()
    assert result.periods.eq(5).all()
    assert result.loc["rule", "cost"] == 29 / 4
    assert result.loc["rule", "fill_rate"] == pytest.approx(1 - 9 / 150)
    assert result.loc["rule", "stockout_rate"] == pytest.approx(2 / 9)
    assert result.loc["draws", "relative_cost"] == 0
    assert result.loc["draws", "win_rate"] == 0.25
    assert result.loc["draws", "tie_rate"] == 0.75
    assert result.loc["levels", "cost"] == (165 + 3 * 20) / 4
    result = inventory_scores(point, series_weight={"A": 0, "B": 1})
    assert (result.windows.item(), result.periods.item()) == (1, 2)


def test_unreleased_window_excluded_before_reading_demand():
    frame = _windows()
    boundary = pd.Timestamp("2025-02-01")
    frame.loc[1, "available_at"] = boundary
    pending = pd.concat([frame.assign(actual=np.nan), _other()])
    actual = inventory_scores(pending, by=("unique_id",), as_of=boundary)
    pd.testing.assert_frame_equal(
        actual, inventory_scores(_other(), by=("unique_id",))
    )
    with pytest.raises(ValueError):
        inventory_scores(frame, as_of=boundary)
    after = boundary + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError):
        inventory_scores(pending, as_of=after)
    assert inventory_scores(frame, as_of=after).cost.item() == 11
    pd.testing.assert_frame_equal(
        inventory_plan(frame),
        inventory_plan(frame.assign(actual="unknown", available_at=pd.NaT)),
    )


def test_sample_optimum_by_exhaustive_search():
    rng = np.random.default_rng(462)
    draws = rng.integers(-4, 40, (8, 3))
    predictions = pd.concat(
        [
            _windows().assign(sample=i, prediction=draw)
            for i, draw in enumerate(draws)
        ]
    )
    quantities = np.arange(41)[:, None, None]
    residual = draws - quantities
    loss = np.maximum(residual * 3, -residual).sum(axis=1)
    result = inventory_plan(predictions, shortage_cost=3)
    np.testing.assert_array_equal(result.quantity, loss.argmin(axis=0))
    assert result.target_quantile.eq(0.75).all()


def test_exact_decimal_cost_ties_and_nonnegative_quantities():
    draws = pd.concat(
        [_windows().assign(sample=i, prediction=i) for i in range(5)]
    )
    result = inventory_plan(draws, shortage_cost=0.3, surplus_cost=0.2)
    assert result.quantity.eq(2).all()
    assert inventory_plan(_windows().assign(prediction=-2)).quantity.eq(0).all()


def test_zero_demand_and_perfect_baseline():
    frame = _windows().assign(actual=0, prediction=0)
    row = inventory_scores(frame, baseline="rule").iloc[0]
    assert np.isnan(row.fill_rate)
    assert np.isnan(row.relative_cost)
    assert row.tie_rate == 1
    assert row.stockout_rate == 0


@pytest.mark.parametrize(
    "cost", [0, -1, True, np.nan, np.inf, {}, {"B": 5}, 1e100]
)
def test_invalid_costs(cost):
    with pytest.raises(ValueError):
        inventory_plan(_windows(), shortage_cost=cost)


@pytest.mark.parametrize(
    "options",
    [
        {"baseline": "unknown"},
        {"by": ("horizon",)},
        {"series_weight": {"A": 0}},
        {"series_weight": {"A": -1}},
    ],
)
def test_invalid_scoring(options):
    with pytest.raises(ValueError):
        inventory_scores(_windows(), **options)


def test_overflow():
    with pytest.raises(ValueError, match="numeric range"):
        inventory_scores(_windows(), shortage_cost=1e308, surplus_cost=1e308)
    tiny = _windows().assign(actual=0, prediction=1e-310)
    # Long double is as short as double on Windows and Apple silicon, where
    # NumPy also warns before the error.
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="numeric range"):
            inventory_scores(
                tiny, tiny.assign(model="big", prediction=1), baseline="rule"
            )


def test_invalid_distributions():
    frame = _windows()
    for levels in ([0.1, 0.9], [0.5, 0.5000000000001]):
        with pytest.raises(ValueError):
            inventory_plan(_quantiles(frame, levels))
    crossing = _quantiles(frame, [0.25, 0.5, 0.75])
    crossing["prediction"] *= -1
    for invalid in (
        crossing,
        crossing.assign(sample=0),
        frame.assign(sample=2),
    ):
        with pytest.raises(ValueError):
            inventory_plan(invalid)


def test_invalid_order_windows():
    frame = _windows()
    for invalid in (
        frame.iloc[0:0],
        frame.drop(columns="ds"),
        frame.assign(train_end=frame.origin),
        frame.assign(horizon=[1, 3, 4]),
        frame.assign(ds=frame.ds.to_numpy()[::-1]),
        frame.assign(fold_origin=frame.origin),
        pd.concat([frame, frame]),
    ):
        with pytest.raises(ValueError):
            inventory_plan(invalid)


def test_unpaired_publications():
    frame = _windows()
    with pytest.raises(ValueError, match="nonnegative"):
        inventory_scores(frame.assign(actual=-1))
    with pytest.raises(ValueError):
        inventory_scores(frame.drop(columns="available_at"))
    second = frame.assign(model="other")
    for invalid in (
        second.iloc[:-1],
        second.assign(actual=0),
        second.assign(available_at=second.available_at + pd.Timedelta(days=1)),
    ):
        with pytest.raises(ValueError):
            inventory_scores(frame, invalid)


def test_distinct_catalogs_by_location():
    first = _quantiles(_windows(), [0.25, 0.5])
    second = _quantiles(_other().assign(model="other"), [0.5, 0.75])
    frame = pd.concat([first, second])
    plan = inventory_plan(frame, shortage_cost={"A": 1 / 3, "B": 3})
    assert plan.quantity.tolist() == [75, 75, 25, 25, 25]


def test_runner_forecasts():
    rentals = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=28),
            "y": [4, 3, 5, 5, 6, 7, 3] * 4,
        }
    )
    models = {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)}
    history = forecast.backtest(
        rentals, models, horizon=3, windows=3, level=None
    )
    report = inventory_scores(history, shortage_cost=3, baseline="last")
    weekly = report.set_index("model").loc["weekly"]
    assert weekly.windows == 3
    assert weekly.cost == 0
    assert weekly.win_rate == 1
    future = forecast.predict(rentals, models, horizon=3)
    assert inventory_plan(future).quantity.tolist() == [3, 3, 3, 4, 3, 5]
