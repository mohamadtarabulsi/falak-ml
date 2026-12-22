# SPDX-License-Identifier: SUL-1.0
"""Check trading results against amounts worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.stats.dsr_pbo import compute_dsr
from falak_ml.stats.pbo import compute_pbo_cscv

_DAYS = pd.to_datetime(["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"])


def _bars(prices=(100.0, 102.0, 101.0, 103.0), name="AAA", days=_DAYS):
    return pd.DataFrame({"unique_id": name, "ds": days, "open": prices})


def _calls(moves=(1, -1, -1), model="swing", name="AAA", days=_DAYS):
    """Issues one forecast per date above or below the last known price."""
    return pd.DataFrame(
        {
            "unique_id": name,
            "origin": days[: len(moves)],
            "horizon": 1,
            "model": model,
            "reference": 50.0,
            "prediction": 50.0 + np.array(moves),
        }
    )


def test_hand_worked_trades():
    """Follows $10,000 traded at a 0.1% spread and a 0.05% commission.

    Buying at 100 and selling at 102 earns $200.00. Shorting at 102 and
    101 earns $98.04 and loses $198.02. Entering costs $10, reversing $20
    and closing $10.
    """
    result = forecast.score_after_costs(
        _calls(), _bars(), spread=0.001, fee=0.0005
    )
    dollars = (result.trades.set_index("ds") * 1).filter(
        ["gross", "cost", "net"]
    ) * 10_000
    np.testing.assert_allclose(
        dollars.gross, [200.00, 98.04, -198.02, 0], atol=0.005
    )
    np.testing.assert_allclose(dollars.cost, [10, 20, 0, 10], atol=1e-9)
    np.testing.assert_allclose(
        dollars.net, [190.00, 78.04, -198.02, -10], atol=0.005
    )
    row = result.summary.iloc[0]
    assert row.turnover == 1.0 and row.periods == 4
    # Four trades of one unit share a gross profit of $100.02.
    assert row.break_even == pytest.approx(0.010002 / 4, abs=1e-6)
    free = forecast.score_after_costs(
        _calls(), _bars(), spread=2 * row.break_even
    )
    assert free.summary.net[0] == pytest.approx(0, abs=1e-15)


def test_zero_cost_equals_gross_and_costs_can_vary_by_series():
    calls = pd.concat([_calls(), _calls(name="BBB")])
    bars = pd.concat([_bars(), _bars(name="BBB")])
    free = forecast.score_after_costs(calls, bars)
    pd.testing.assert_series_equal(
        free.trades.net, free.trades.gross, check_names=False
    )
    paid = forecast.score_after_costs(
        calls, bars, fee={"AAA": 0.0, "BBB": 0.01}, spread=0.0
    )
    costs = paid.trades.groupby("unique_id").cost.sum()
    np.testing.assert_allclose(costs, [0, 0.04])
    # The portfolio averages both series in each period.
    np.testing.assert_allclose(
        paid.returns.swing, free.returns.swing - [0.005, 0.01, 0, 0.005]
    )


def test_fills_ignore_every_price_known_to_the_forecast():
    """The bar before origin made the forecast and can't be traded."""
    days = pd.bdate_range("2025-01-01", periods=60)
    rng = np.random.default_rng(0)
    bars = _bars(100 + rng.normal(size=60).cumsum(), days=days)
    late = _calls(rng.choice([-1, 1], 20), days=days[30:])
    result = forecast.score_after_costs(late, bars, spread=0.001)
    assert result.trades.ds.min() == days[30]
    changed = bars.assign(open=bars.open.where(bars.ds >= days[30], 1.0))
    again = forecast.score_after_costs(late, changed, spread=0.001)
    pd.testing.assert_frame_equal(again.trades, result.trades)
    # Without an open price, orders fill at the close of the same bar.
    closes = bars.rename(columns={"open": "close"})
    again = forecast.score_after_costs(late, closes, spread=0.001)
    pd.testing.assert_frame_equal(again.trades, result.trades)


def test_halts_and_longer_horizons():
    """Orders wait for the next bar, and the newest order wins."""
    halted = _bars().drop(index=1)
    result = forecast.score_after_costs(_calls((1, 0, -1)), halted)
    assert result.trades.position.tolist() == [1, -1, 0]
    assert result.trades.ds.tolist() == list(_DAYS[[0, 2, 3]])
    longer = pd.concat([_calls((1,)).assign(horizon=lead) for lead in (1, 2)])
    held = forecast.score_after_costs(longer, _bars())
    assert held.trades.position.tolist() == [1, 1, 0]
    short = forecast.score_after_costs(longer, _bars(), horizon=1)
    assert short.trades.position.tolist() == [1, 0]


def test_costs_change_which_model_wins():
    """A fast signal wins before costs and a slow one wins after them."""
    rng = np.random.default_rng(3)
    size = 1500
    days = pd.bdate_range("2019-01-01", periods=size + 1)
    slow = np.zeros(size)
    for day in range(1, size):
        slow[day] = 0.98 * slow[day - 1] + rng.normal(0, 0.0003)
    fast = rng.normal(0, 0.002, size)
    growth = slow + fast + rng.normal(0, 0.008, size)
    bars = _bars(100 * np.exp(np.append(0, growth.cumsum())), days=days)
    calls = pd.concat(
        [
            _calls(np.sign(slow + fast), "both", days=days),
            _calls(np.sign(slow), "slow", days=days),
        ]
    )
    free = forecast.score_after_costs(calls, bars, periods_per_year=252)
    paid = forecast.score_after_costs(
        calls, bars, spread=0.002, fee=0.0005, periods_per_year=252
    )
    assert free.summary.model.tolist() == ["both", "slow"]
    assert paid.summary.model.tolist() == ["slow", "both"]
    assert list(paid.returns) == ["slow", "both"]
    assert paid.summary.turnover[1] > 5 * paid.summary.turnover[0]
    sharpe = paid.returns.slow.mean() / paid.returns.slow.std() * 252**0.5
    assert paid.summary.sharpe[0] == pytest.approx(sharpe)
    trials = [paid.decimals(name) for name in paid.returns]
    assert 0 <= compute_dsr(trials[0], n_trials=2) <= 1
    assert 0 <= compute_pbo_cscv(trials) <= 1


def test_custom_positions():
    """A user can require a larger move before trading."""
    calls = _calls((3, 1, -3))
    result = forecast.score_after_costs(
        calls,
        _bars(),
        signal=lambda rows: np.where(rows.prediction > 52, 0.5, 0),
    )
    assert result.trades.position.tolist() == [0.5, 0, 0, 0]
    assert result.summary.turnover[0] == 0.25


def test_scores_a_backtest():
    days = pd.bdate_range("2025-01-01", periods=80)
    rng = np.random.default_rng(1)
    closes = 100 + rng.normal(size=80).cumsum()
    history = pd.DataFrame({"unique_id": "AAA", "ds": days, "y": closes})
    rows = forecast.backtest(
        history,
        {
            "same": forecast.seasonal(1),
            "ridge": forecast.regression(lags=(1, 2), calendar=False),
        },
        horizon=1,
        windows=20,
        freq="B",
    )
    bars = history.rename(columns={"y": "close"})
    result = forecast.score_after_costs(rows, bars, spread=0.001)
    idle = result.summary.set_index("model").loc["same"]
    assert idle.turnover == 0 and np.isnan(idle.break_even)
    assert np.isnan(idle.sharpe)
    assert len(result.returns) == 20


@pytest.mark.parametrize(
    "change, message",
    [
        ({"bars": _bars((0.0, 1, 1, 1))}, "positive open prices"),
        ({"bars": pd.concat([_bars(), _bars()])}, "one bar per series"),
        ({"bars": _bars(name="BBB")}, "No bars for 'AAA'"),
        ({"bars": _bars().iloc[:, :2]}, "Expected bars with"),
        ({"bars": _bars(days=_DAYS.tz_localize("UTC"))}, "time zone"),
        ({"bars": _bars(days=_DAYS - pd.Timedelta(9, "D"))}, "No bar on or"),
        ({"forecasts": _calls().drop(columns="reference")}, "with columns"),
        ({"forecasts": _calls().iloc[:0]}, "point forecasts"),
        ({"forecasts": pd.concat([_calls()] * 2)}, "one forecast per"),
        ({"horizon": 2}, "No forecasts for horizon 2"),
        ({"spread": -0.1}, "spread must be"),
        ({"fee": {"BBB": 0.1}}, "No fee for 'AAA'"),
        ({"periods_per_year": 0}, "periods_per_year"),
        ({"signal": lambda rows: np.full(len(rows), 2.0)}, "from -1 to 1"),
        ({"signal": lambda rows: [1.0]}, "one position"),
    ],
)
def test_rejects_invalid_inputs(change, message):
    options = {"forecasts": _calls(), "bars": _bars(), **change}
    with pytest.raises(ValueError, match=message):
        forecast.score_after_costs(**options)
