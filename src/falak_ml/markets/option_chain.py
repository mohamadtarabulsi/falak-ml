# SPDX-License-Identifier: SUL-1.0
"""Reads what the prices of options say about the market."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import optimize

from falak_ml.forecast import data as sources
from falak_ml.markets import _chain_columns
from falak_ml.markets import _chain_faults
from falak_ml.markets import _chain_words
from falak_ml.markets import _option_math

_RATE = 0.04
# Moves of the price among which the turn of the dealers is looked for.
_REACH = 0.2
_WIDE = 0.5


@dataclasses.dataclass(frozen=True, eq=False)
class OptionChain:
    """What option prices imply.

    Attributes:
        contracts: One row per contract with its price, volatility, Greeks,
            chance to end above the strike and what is wrong with the quote.
        expiries: One row per underlying and expiry with the expected move.
        strikes: Gamma of the dealers by underlying and strike. Empty without
            open interest.
        spots: Price of each underlying, the gamma of the dealers and where
            it turns.
        moment: When the quotes were made, if the table says so.
        notes: What was assumed.
    """

    contracts: pd.DataFrame
    expiries: pd.DataFrame
    strikes: pd.DataFrame
    spots: pd.DataFrame
    moment: pd.Timestamp | None
    notes: tuple[str, ...]

    def report(self) -> str:
        """Explains the prices in plain sentences."""
        lines = []
        for name, spot in self.spots.iterrows():
            rows = self.expiries[self.expiries["underlying"] == name]
            lines += _chain_words.about(name, spot, rows)
        lines += ["The quotes:", *_chain_words.quality(self.contracts)]
        lines += ["", "What was assumed:"]
        return "\n".join([*lines, *(f"- {note}" for note in self.notes)])


def _along(one: pd.DataFrame) -> pd.Series:
    """Returns the slope of the volatility along the strikes."""
    rows = one[one["iv"].notna()].sort_values("strike")
    # Contracts out of the money have the more reliable prices.
    outside = rows[(rows["strike"] - rows["forward"]) * rows["side"] >= 0]
    rows = outside.drop_duplicates("strike")
    if len(rows) < 3:
        return pd.Series(0.0, index=one.index)
    strikes = rows["strike"].to_numpy()
    slope = np.gradient(rows["iv"].to_numpy(), strikes)
    return pd.Series(np.interp(one["strike"], strikes, slope), index=one.index)


def _at(rows: pd.DataFrame, column: str, place: float) -> float:
    """Reads the volatility at a place between two contracts."""
    rows = rows.dropna(subset=[column, "iv"]).sort_values(column)
    if rows.empty or not rows[column].min() <= place <= rows[column].max():
        return float("nan")
    return float(np.interp(place, rows[column], rows["iv"]))


def _hurts_least(one: pd.DataFrame) -> float:
    """Returns the price at expiry at which all options pay the least."""
    strikes = np.unique(one["strike"])
    gains = (strikes[:, None] - one["strike"].to_numpy()) * one[
        "side"
    ].to_numpy()
    paid = np.clip(gains, 0, None) @ one["held"].fillna(0).to_numpy()
    return float(strikes[paid.argmin()]) if paid.any() else float("nan")


def _summary(one: pd.DataFrame) -> dict:
    """Describes one expiry."""
    ahead, years = one["forward"].iloc[0], one["years"].iloc[0]
    outside = one[(one["strike"] - ahead) * one["side"] >= 0]
    middle = _at(outside.drop_duplicates("strike"), "strike", ahead)
    puts = _at(outside[outside["side"] < 0], "delta", -0.25)
    calls = _at(outside[outside["side"] > 0], "delta", 0.25)
    move = middle * np.sqrt(years)
    held = "held" in one
    return {
        "days": years * 365,
        "contracts": len(one),
        "forward": ahead,
        "volatility": middle,
        "expected_move": np.expm1(move),
        "low": ahead * np.exp(-move),
        "high": ahead * np.exp(move),
        "skew": puts - calls,
        "hurts_least": _hurts_least(one) if held else np.nan,
    }


def _weights(chain: pd.DataFrame, shares: float) -> np.ndarray:
    """Returns what dealers hold if customers sell calls and buy puts."""
    return (chain["held"].fillna(0) * chain["side"] * shares).to_numpy()


def _gamma_at(
    one: pd.DataFrame, rate: float, shares: float, move: float
) -> np.ndarray:
    """Returns the money that dealers trade per 1% if the price has moved."""
    terms = _option_math.Terms.of(one, rate)
    grown = 1 + move
    terms = dataclasses.replace(
        terms, spot=terms.spot * grown, ahead=terms.ahead * grown
    )
    each = terms.gamma() * terms.spot**2 * 0.01
    return np.nan_to_num(each) * _weights(one, shares)


def _turn(one: pd.DataFrame, rate: float, shares: float) -> float:
    """Finds the nearest price at which the gamma of the dealers is zero."""

    def total(move: float) -> float:
        return float(_gamma_at(one, rate, shares, move).sum())

    moves = np.linspace(-_REACH, _REACH, 41)
    signs = np.sign([total(move) for move in moves])
    places = np.flatnonzero(signs[:-1] * signs[1:] < 0)
    if not places.size:
        return float("nan")
    place = places[np.abs(moves[places]).argmin()]
    move = optimize.brentq(total, moves[place], moves[place + 1])
    return float(one["spot"].iloc[0] * (1 + move))


def _overall(chain: pd.DataFrame, rate: float, shares: float) -> pd.DataFrame:
    """Describes each underlying."""
    rows = {}
    for name, one in chain.groupby("underlying"):
        rows[name] = {
            "price": one["spot"].iloc[0],
            "dealer_gamma": np.nan,
            "gamma_open": np.nan,
            "turns_at": np.nan,
            "puts_per_call": np.nan,
        }
        if "held" not in one or not one["held"].gt(0).any():
            continue
        usable = one[one["iv"].notna()]
        calls = one.loc[one["side"] > 0, "held"].sum()
        puts = one.loc[one["side"] < 0, "held"].sum()
        each = _gamma_at(usable, rate, shares, 0)
        rows[name] |= {
            "dealer_gamma": each.sum(),
            "gamma_open": np.abs(each).sum(),
            "turns_at": _turn(usable, rate, shares),
            "puts_per_call": puts / calls if calls else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _forwards(chain: pd.DataFrame, rate: float) -> tuple[pd.DataFrame, str]:
    """Adds the forward price of each expiry and the price now."""
    keys = ["underlying", "years"]
    chain["forward"] = np.nan
    for _, one in chain.groupby(keys):
        chain.loc[one.index, "forward"] = _option_math.forward(one, rate)
    note = "The price for later comes from calls and puts with the same strike."
    now = chain["forward"] * np.exp(-rate * chain["years"])
    if "spot" not in chain or chain["spot"].isna().all():
        if now.isna().all():
            raise ValueError(
                "The table has no price of the underlying, and no strike with "
                "both a call and a put to find it. Pass it with --spot"
            )
        first = now.groupby(chain["underlying"]).transform("first")
        chain["spot"] = first
        note = f"{note} So does the price now, which the table lacks."
    # Without a pair, the price is expected to grow with the interest.
    grown = chain["spot"] * np.exp(rate * chain["years"])
    chain["forward"] = chain["forward"].fillna(grown)
    return chain, note


def _latest(chain: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keeps the last quotes if the table holds several moments."""
    if "moment" not in chain or chain["moment"].nunique() < 2:
        return chain, []
    last = chain["moment"].max()
    kept = chain[chain["moment"] == last]
    count = chain["moment"].nunique()
    said = f"{count:,} moments are in the table"
    return kept, [f"{said}. Only the last one was used, {last}."]


def _valued(chain: pd.DataFrame, rate: float) -> pd.DataFrame:
    """Adds the volatility, the Greeks and the chances to each contract."""
    chain["iv"] = _option_math.volatility(chain, rate)
    terms = _option_math.Terms.of(chain, rate)
    chain = chain.assign(**terms.greeks())
    groups = chain.groupby(["underlying", "years"], group_keys=False)
    slope = pd.concat([_along(one) for _, one in groups]).reindex(chain.index)
    above = terms.ends_above(slope.to_numpy())
    chain["chance_above"] = np.where(chain["iv"].notna(), above, np.nan)
    return chain


def _checked(chain: pd.DataFrame, rate: float) -> pd.DataFrame:
    """Says what is wrong with each quote."""
    problem = chain["problem"]
    over = chain["years"].le(0) | chain["years"].isna()
    problem = problem.mask(over, "already expired")
    odd = chain["strike"].isna() | chain["side"].isna()
    problem = problem.mask(odd, "no strike, call or put")
    problem = problem.mask(
        problem.eq("") & chain["iv"].isna(), "costs less than it is worth now"
    )
    quoted = {"bid", "ask"} <= set(chain)
    if quoted:
        usable = chain[problem.eq("")].assign(
            low=lambda rows: rows["bid"], high=lambda rows: rows["ask"]
        )
        wrong = _chain_faults.find(usable, rate)
        problem = problem.mask(
            wrong.reindex(chain.index, fill_value=False),
            "contradicts the quote of a neighbor",
        )
        wide = (chain["ask"] - chain["bid"]) > _WIDE * chain["price"]
        problem = problem.mask(
            problem.eq("") & wide, "the spread is over half of the price"
        )
    return chain.assign(problem=problem)


def _notes(rate: float, shares: float, said: list[str], held: bool) -> list:
    """Lists the assumptions."""
    notes = [
        *said,
        f"Interest is {rate:.1%} per year.",
        "Options are valued as European ones. Shares pay American ones, whose "
        "puts are worth a little more.",
        "The chances are those that prices imply. They include the premium "
        "that insurance costs, so big falls are rarer than they say.",
    ]
    if held:
        notes.append(
            f"A contract is for {shares:g} units. Customers are taken to sell "
            "calls and buy puts, and dealers to hold the other side."
        )
    return notes


def read_options(
    data: sources.DataSource,
    *,
    on: str | None = None,
    spot: float | None = None,
    rate: float = _RATE,
    shares: float | None = None,
) -> OptionChain:
    """Finds the volatility, Greeks and expected moves in option prices.

    Needs the options extra.

    Args:
        data: Table with one row per contract: strike, expiry, call or put,
            and bid and ask or a last price. Codes such as SPY261218C00600000
            or BTC-25DEC26-100000-C name a contract as well.
        on: Date of the quotes, if the table has none.
        spot: Price of the underlying, if the table has none.
        rate: Interest per year as a fraction.
        shares: Units per contract. By default 100, or 1 for coins.

    Returns:
        Tables per contract, expiry and strike, with a report.

    Raises:
        ImportError: If Falak Options isn't installed.
        ValueError: If a part of the contracts can't be found.
    """
    _option_math.solver()
    chain = _chain_columns.read(sources.read_data(data), on)
    shares = shares or chain.attrs["shares"]
    chain = chain.reset_index(drop=True)
    if spot is not None:
        chain["spot"] = float(spot)
    chain, said = _latest(chain)
    chain["price"], chain["problem"] = _chain_columns.price(chain)
    dead = chain["years"].le(0) | chain["strike"].isna() | chain["side"].isna()
    if dead.all():
        raise ValueError("Every contract has expired or can't be read")
    alive, note = _forwards(chain[~dead].copy(), rate)
    chain = _checked(
        pd.concat([_valued(alive, rate), chain[dead]]).sort_index(), rate
    )
    good = chain[~chain["problem"].str.contains("contradicts|expired|no str")]
    expiries = pd.DataFrame(
        [
            {"underlying": name, **_summary(one)}
            for (name, _), one in good.groupby(["underlying", "years"])
        ]
    )
    held = "held" in good and bool(good["held"].gt(0).any())
    strikes = pd.DataFrame(columns=["underlying", "strike", "dealer_gamma"])
    if held:
        each = good.assign(dealer_gamma=_gamma_at(good, rate, shares, 0))
        strikes = each.groupby(["underlying", "strike"], as_index=False)[
            "dealer_gamma"
        ].sum()
    moment = chain["moment"].max() if "moment" in chain else None
    return OptionChain(
        chain.drop(columns=["low", "high"], errors="ignore"),
        expiries,
        strikes,
        _overall(good, rate, shares),
        moment,
        tuple(_notes(rate, shares, [*said, note], held)),
    )
