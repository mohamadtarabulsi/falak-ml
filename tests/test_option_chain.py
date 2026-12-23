# SPDX-License-Identifier: SUL-1.0
"""Tests that option prices are read back as what they were made from."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import markets
from falak_ml._commands import _questions

batch = pytest.importorskip("falak_options.batch")

_DAY = pd.Timestamp("2026-12-18")
_LEVEL = {"2027-01-15": 0.2, "2027-06-18": 0.18}
_RATE, _YIELD, _SPOT = 0.04, 0.012, 600.0


def _years(expiry) -> float:
    return (pd.Timestamp(expiry) - _DAY).days / 365


def _smile(strike, years, level):
    """Returns a volatility that is higher for lower strikes."""
    ahead = _SPOT * np.exp((_RATE - _YIELD) * years)
    away = np.log(strike / ahead) / np.sqrt(years + 0.05)
    return level - 0.05 * away + 0.1 * away**2


def _value(strike, years, vol, call, spot=_SPOT) -> float:
    return float(
        batch.european_prices(
            spot=spot,
            strike=strike,
            time_to_expiry_years=years,
            risk_free_rate=_RATE,
            volatility=vol,
            is_call=call,
            dividend_yield=_YIELD,
        )[0]
    )


@pytest.fixture(name="chain", scope="module")
def _chain() -> pd.DataFrame:
    """Prices of two expiries with a known volatility and a narrow spread."""
    rows = []
    for expiry, level in _LEVEL.items():
        years = _years(expiry)
        for strike in np.arange(520.0, 681, 10):
            vol = _smile(strike, years, level)
            for call in (True, False):
                price = _value(strike, years, vol, call)
                rows.append(
                    {
                        "Expiry": expiry,
                        "Strike": strike,
                        "CP": "C" if call else "P",
                        "Bid": price * 0.999,
                        "Ask": price * 1.001,
                        "Open Interest": 100 if call else 50,
                        "vol": vol,
                        "years": years,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(name="found", scope="module")
def _found(chain) -> markets.OptionChain:
    return markets.read_options(
        chain.drop(columns=["vol", "years"]), on="2026-12-18", spot=_SPOT
    )


def test_the_volatility_is_the_one_behind_the_prices(chain, found):
    """No contract is off by more than its spread allows."""
    assert found.contracts["problem"].eq("").all()
    assert np.allclose(found.contracts["iv"], chain["vol"], atol=2e-3)
    expected = [
        _smile(ahead, _years(day), level)
        for ahead, (day, level) in zip(
            found.expiries["forward"], _LEVEL.items()
        )
    ]
    assert np.allclose(found.expiries["volatility"], expected, atol=2e-3)
    ahead = [_SPOT * np.exp((_RATE - _YIELD) * _years(day)) for day in _LEVEL]
    assert np.allclose(found.expiries["forward"], ahead, rtol=1e-3)
    assert (found.expiries["skew"] > 0).all()


def test_the_greeks_are_the_slopes_of_an_exact_price(chain, found):
    """Small steps in the price, time and volatility give the same numbers."""
    for place in (4, 5, 20, 33, 50, 61):
        row, got = chain.loc[place], found.contracts.loc[place]
        call, years = row["CP"] == "C", row["years"]

        def value(spot=_SPOT, later=0.0, rougher=0.0):
            # pylint: disable-next=cell-var-from-loop
            terms = (row["Strike"], years - later, row["vol"] + rougher, call)
            return _value(*terms, spot=spot)

        slope = (value(_SPOT + 0.5) - value(_SPOT - 0.5)) / 1
        bend = value(_SPOT + 1) - 2 * value() + value(_SPOT - 1)
        decay = value(later=1 / 365) - value()
        lift = (value(rougher=0.005) - value(rougher=-0.005)) / 1
        assert got["delta"] == pytest.approx(slope, abs=0.01)
        assert got["gamma"] == pytest.approx(bend, rel=0.05)
        assert got["theta_day"] == pytest.approx(decay, rel=0.08, abs=0.01)
        assert got["vega_1pt"] == pytest.approx(lift, rel=0.03)


def test_the_chances_come_from_the_prices_alone(chain, found):
    """A narrow bet on two strikes costs what the chance says."""
    calls = chain["CP"].eq("C") & chain["Expiry"].eq("2027-06-18")
    price = (chain["Bid"] + chain["Ask"])[calls].to_numpy() / 2
    strike = chain.loc[calls, "Strike"].to_numpy()
    grown = np.exp(_RATE * _years("2027-06-18"))
    paid = -(price[2:] - price[:-2]) / (strike[2:] - strike[:-2]) * grown
    said = found.contracts.loc[calls, "chance_above"].to_numpy()[1:-1]
    assert np.allclose(said, paid, atol=0.015)


def test_quotes_that_contradict_each_other_are_named(chain):
    """One price that is too high and quotes nobody can use stand out."""
    data = chain.drop(columns=["vol", "years"]).copy()
    data.loc[8, ["Bid", "Ask"]] = [90.0, 91.0]
    data.loc[21, "Bid"] = data.loc[21, "Ask"] + 1
    data.loc[25, "Bid"] = 0
    found = markets.read_options(data, on="2026-12-18", spot=_SPOT)
    problem = found.contracts["problem"]
    assert problem[8].startswith("contradicts")
    assert problem[21] == "bid above ask"
    assert problem[25] == "nobody buys"
    # The neighbors of a wrong quote may look wrong as well.
    assert problem.ne("").sum() <= 6
    assert found.expiries["volatility"][0] == pytest.approx(0.2, abs=0.005)


def test_codes_name_the_contract_and_the_price_is_found(chain):
    """Tables of Yahoo have a code, no price and the time of the last trade."""
    dates = pd.to_datetime(chain["Expiry"]).dt.strftime("%y%m%d")
    strikes = (chain["Strike"] * 1000).astype(int).astype(str).str.zfill(8)
    data = pd.DataFrame(
        {
            "contractSymbol": "SPY" + dates + chain["CP"] + strikes,
            "lastTradeDate": "2026-12-17 15:00:00+00:00",
            "bid": chain["Bid"],
            "ask": chain["Ask"],
        }
    )
    data.loc[3, "lastTradeDate"] = "2026-12-18 21:00:00+00:00"
    found = markets.read_options(data)
    assert len(found.contracts) == len(chain)
    # The dividend until the first expiry can't be told from the price.
    assert found.spots.loc["SPY", "price"] == pytest.approx(_SPOT, rel=2e-3)
    assert np.allclose(found.contracts["iv"], chain["vol"], atol=3e-3)
    assert found.strikes.empty


def test_coins_are_priced_in_dollars(chain):
    """Prices as parts of a coin give the same volatility."""
    rows = chain[chain["Expiry"].eq("2027-06-18")]
    data = pd.DataFrame(
        {
            "instrument_name": [
                f"BTC-18JUN27-{strike:.0f}-{kind}"
                for strike, kind in zip(rows["Strike"], rows["CP"])
            ],
            "best_bid_price": rows["Bid"] / _SPOT,
            "best_ask_price": rows["Ask"] / _SPOT,
            "underlying_price": _SPOT,
            "open_interest": 10.0,
        }
    )
    found = markets.read_options(data, on="2026-12-18 08:00")
    assert np.allclose(found.contracts["iv"], rows["vol"], atol=3e-3)
    assert "A contract is for 1 units" in " ".join(found.notes)


def test_dealers_turn_where_their_gamma_is_zero(chain):
    """Calls above and puts below make dealers calm one side only."""
    data = chain.drop(columns=["vol", "years"]).copy()
    above = data["CP"].eq("C") & data["Strike"].eq(640)
    below = data["CP"].eq("P") & data["Strike"].eq(560)
    data["Open Interest"] = 1000 * (above | below).astype(int)
    found = markets.read_options(data, on="2026-12-18", spot=_SPOT)
    turn = found.spots["turns_at"].iloc[0]
    assert 560 < turn < 640
    moved = markets.read_options(data, on="2026-12-18", spot=turn)
    total = found.strikes["dealer_gamma"].abs().sum()
    assert abs(moved.spots["dealer_gamma"].iloc[0]) < 0.3 * total


def test_missing_parts_are_named(chain):
    """The error says what to add."""
    data = chain.drop(columns=["vol", "years"])
    with pytest.raises(ValueError, match="--on"):
        markets.read_options(data)
    with pytest.raises(ValueError, match="strike"):
        markets.read_options(data.drop(columns="Strike"), on="2026-12-18")
    with pytest.raises(ValueError, match="expired"):
        markets.read_options(data, on="2028-01-01", spot=_SPOT)


def test_the_menu_and_the_command(chain, tmp_path, monkeypatch, capsys):
    """The menu asks for the date only if the table has none."""
    path = tmp_path / "data.csv"
    chain.drop(columns=["vol", "years"]).to_csv(path, index=False)
    question = _questions.overview(path).questions[0]
    assert question.command[0] == "options" and not question.ready
    chain.drop(columns=["vol", "years"]).assign(quote_date="2026-12-18").to_csv(
        path, index=False
    )
    question = _questions.overview(path).questions[0]
    assert question.command == ("options", str(path)) and question.ready
    monkeypatch.setattr(sys, "argv", ["falak-ml", "options", str(path)])
    __main__.main()
    folder = tmp_path / "data-options"
    said = capsys.readouterr().out
    assert (folder / "report.txt").read_text(encoding="utf-8") in said
    assert len(pd.read_csv(folder / "contracts.csv")) == len(chain)
    assert "two times out of three" in said
