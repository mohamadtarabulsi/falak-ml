# SPDX-License-Identifier: SUL-1.0
"""Score forecasts by what is left after paying to trade on them."""

from collections import abc
import dataclasses
import decimal

import numpy as np
import numpy.typing as npt
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast import trial_log

_KEYS = ["unique_id", "ds"]
_ROWS = {"unique_id", "origin", "horizon", "model", "prediction", "reference"}
Cost = float | abc.Mapping[str, float]
Signal = abc.Callable[[pd.DataFrame], npt.ArrayLike]


@dataclasses.dataclass(frozen=True, eq=False)
class AfterCosts:
    """Trading results of each model on the same prices.

    Attributes:
        summary: One row per model ordered by mean net return.
        returns: Net return per period with one column per model, averaged
            over series. Series without a price that period are left out.
        trades: One row per model, series and period with the position,
            fill price, amount traded, gross return, cost and net return.
    """

    summary: pd.DataFrame
    returns: pd.DataFrame
    trades: pd.DataFrame

    def decimals(self, model: str) -> list[decimal.Decimal]:
        """Returns a model's net returns for compute_dsr and compute_pbo."""
        return [decimal.Decimal(repr(float(x))) for x in self.returns[model]]


def direction(rows: pd.DataFrame) -> np.ndarray:
    """Buys one unit when the forecast is above the last known value."""
    return np.sign(rows["prediction"] - rows["reference"]).to_numpy()


def _prices(bars):
    """Checks bars and picks the price at which orders fill."""
    price = "open" if "open" in bars else "close"
    if not {*_KEYS, price}.issubset(bars) or bars.empty:
        raise ValueError("Expected bars with unique_id, ds and open or close")
    dates = bars["ds"]
    if not pd.api.types.is_integer_dtype(dates.dtype):
        dates = pd.to_datetime(dates).dt.as_unit("ns")
        if dates.dt.tz is not None:
            raise ValueError("Convert ds to dates without a time zone")
    table = pd.DataFrame(
        {
            "unique_id": bars["unique_id"].to_numpy(),
            "ds": dates.to_numpy(),
            "price": bars[price].to_numpy(dtype=float),
        }
    )
    values = table["price"].to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"Expected positive {price} prices")
    if table["ds"].isna().any() or table.duplicated(_KEYS).any():
        raise ValueError("Expected one bar per series and date")
    return {
        key: group.reset_index(drop=True)
        for key, group in table.sort_values(_KEYS).groupby("unique_id")
    }


def _rate(cost, names, label):
    """Expands one rate, or one rate per series, to every series."""
    if isinstance(cost, abc.Mapping):
        missing = set(names).difference(cost)
        if missing:
            raise ValueError(f"No {label} for {sorted(missing)[0]!r}")
        rates = {name: float(cost[name]) for name in names}
    else:
        rates = dict.fromkeys(names, float(cost))
    if not all(np.isfinite(x) and x >= 0 for x in rates.values()):
        raise ValueError(f"{label} must be a nonnegative fraction of price")
    return rates


def _signals(rows, horizon, signal):
    """Turns the forecasts for one lead into a position per forecast date."""
    if not isinstance(rows, pd.DataFrame) or not _ROWS.issubset(rows):
        raise ValueError(f"Expected forecasts with columns {sorted(_ROWS)}")
    if rows.empty or "sample" in rows or "quantile" in rows:
        raise ValueError("Expected point forecasts")
    leads = rows["horizon"]
    lead = leads.max() if horizon is None else horizon
    lead = _validation.positive(lead, "horizon")
    rows = rows[leads == lead].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"No forecasts for horizon {lead}")
    if rows.duplicated(["model", "unique_id", "origin"]).any():
        raise ValueError("Expected one forecast per model, series and date")
    position = np.asarray(signal(rows.copy()), dtype=float)
    if position.shape != (len(rows),) or not (np.abs(position) <= 1).all():
        raise ValueError("signal must return one position from -1 to 1 per row")
    return rows.assign(position=position), lead


def _hold(orders, bars, lead, rate):
    """Fills each order at the first later bar and holds it until the next."""
    dates = bars["ds"].to_numpy()
    prices = bars["price"].to_numpy()
    orders = orders.sort_values("origin")
    # The forecast used data from before origin, so origin is the first bar
    # that can still be traded.
    fills = dates.searchsorted(orders["origin"].to_numpy(), side="left")
    # A halted series can receive several orders before it trades again.
    latest = np.append(fills[1:] != fills[:-1], True) & (fills < len(dates))
    fills = fills[latest]
    if fills.size == 0:
        return None
    positions = orders["position"].to_numpy()[latest]
    stop = min(fills[-1] + lead, len(dates) - 1)
    index = np.arange(fills[0], stop + 1)
    held = positions[fills.searchsorted(index, side="right") - 1]
    held[-1] = 0.0
    traded = np.abs(np.diff(held, prepend=0.0))
    growth = np.append(prices[index[1:]] / prices[index[:-1]] - 1, 0.0)
    return pd.DataFrame(
        {
            "ds": dates[index],
            "position": held,
            "price": prices[index],
            "traded": traded,
            "gross": held * growth,
            "cost": traded * rate,
        }
    )


def _summary(trades, returns, periods_per_year):
    """Averages over series first so that periods have equal weight."""
    table = []
    for model, net in returns.items():
        rows = trades[trades["model"] == model]
        daily = rows.groupby("ds")[["gross", "cost", "traded"]].mean()
        gross, cost, traded = daily.mean()
        spread = net.std()
        table.append(
            {
                "model": model,
                "periods": len(net),
                "gross": gross,
                "cost": cost,
                "net": net.mean(),
                "turnover": traded,
                "break_even": gross / traded if traded > 0 else np.nan,
                "sharpe": (
                    net.mean() / spread * np.sqrt(periods_per_year)
                    if spread > 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(table).sort_values(
        "net", ascending=False, kind="stable", ignore_index=True
    )


def score_after_costs(
    forecasts: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    spread: Cost = 0.0,
    fee: Cost = 0.0,
    horizon: int | None = None,
    signal: Signal = direction,
    periods_per_year: float = 1.0,
) -> AfterCosts:
    """Trades every model's forecasts and subtracts what the trades cost.

    A forecast issued for origin fills at that date's bar, the first one
    after the data it was made from. The position stays until the next
    forecast date and the last one closes after horizon bars. Returns use
    one unit of capital per series each period, without compounding.

    Args:
        forecasts: Rows from backtest, the backtest of run or a predictor's
            validation_predictions, with one or more models.
        bars: Prices with unique_id, ds and open. Fills use close when there
            is no open column. Include the bar after the last forecast.
        spread: Full distance between bid and ask as a fraction of price.
            Every trade pays half. Pass a mapping for one value per series.
        fee: Commission and other charges as a fraction of the amount
            traded, or a mapping of one value per series.
        horizon: Forecast lead that sets the position, the longest by
            default.
        signal: Function that receives one row per model, series and origin
            and returns positions from -1 to 1. The default is long when
            the prediction is above the last known value, else short.
        periods_per_year: Scales the Sharpe ratio, such as 252 for daily
            bars. The default leaves it per period.

    Returns:
        A summary, net returns per period and the individual trades. turnover
        is the average amount traded per period. break_even is the cost per
        amount traded at which the gross profit is used up.

    Raises:
        ValueError: Invalid prices, forecasts, costs or positions, or
            forecasts without a later bar.
    """
    orders, lead = _signals(forecasts, horizon, signal)
    prices = _prices(bars)
    names = list(orders["unique_id"].unique())
    missing = set(names).difference(prices)
    if missing:
        raise ValueError(f"No bars for {sorted(missing)[0]!r}")
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    halves = _rate(spread, names, "spread")
    fees = _rate(fee, names, "fee")
    parts = []
    groups = orders.groupby(["model", "unique_id"], observed=True, sort=False)
    for (model, name), group in groups:
        rate = halves[name] / 2 + fees[name]
        held = _hold(group, prices[name], lead, rate)
        if held is not None:
            held.insert(0, "unique_id", name)
            held.insert(0, "model", model)
            parts.append(held)
    if not parts:
        raise ValueError("No bar on or after the first forecast date")
    trades = pd.concat(parts, ignore_index=True)
    trades["net"] = trades["gross"] - trades["cost"]
    returns = trades.pivot_table(
        index="ds", columns="model", values="net", observed=True, sort=False
    ).sort_index()
    returns.columns.name = None
    summary = _summary(trades, returns, float(periods_per_year))
    result = AfterCosts(summary, returns[list(summary["model"])], trades)
    trial_log.record_trades(signal, lead, result)
    return result
