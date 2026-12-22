# SPDX-License-Identifier: SUL-1.0
"""Values European options from the forward price of their expiry."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

_YEAR = 365
_NEAREST = 10


def solver():
    """Returns the volatility solver of Falak Options."""
    try:
        # pylint: disable-next=import-outside-toplevel
        from falak_options import iv_vec
    except ImportError as error:
        raise ImportError(
            "Option chains need: python -m pip install 'falak-ml[options]'"
        ) from error
    return iv_vec.solve_iv_vec


def forward(one: pd.DataFrame, rate: float) -> float:
    """Returns the price for delivery that calls and puts agree on.

    A call minus a put with the same strike is worth the forward price minus
    the strike. The strikes where both cost about the same show it best.

    Args:
        one: Contracts of one expiry with strike, side, price and years.
        rate: Interest per year.

    Returns:
        The median over up to ten strikes, or NaN without any pair.
    """
    sides = one.pivot_table(index="strike", columns="side", values="price")
    if not {1.0, -1.0} <= set(sides):
        return float("nan")
    apart = (sides[1.0] - sides[-1.0]).dropna()
    near = apart.loc[apart.abs().sort_values(kind="stable").index[:_NEAREST]]
    grown = near * np.exp(rate * one["years"].iloc[0])
    return float((grown + grown.index).median())


def volatility(chain: pd.DataFrame, rate: float) -> np.ndarray:
    """Finds the yearly volatility that explains each price."""
    usable = (
        chain[["price", "strike", "years", "forward"]].gt(0).all(axis=1)
        & chain["side"].notna()
    ).to_numpy()
    found = np.full(len(chain), np.nan)
    if usable.any():
        rows = chain[usable]
        found[usable] = solver()(
            spot=rows["forward"].to_numpy(float),
            strike=rows["strike"].to_numpy(float),
            tte_years=rows["years"].to_numpy(float),
            rate=rate,
            price=rows["price"].to_numpy(float),
            is_call=(rows["side"] > 0).to_numpy(),
            # A forward price has no drift of its own.
            q=rate,
        )
    return found


@dataclasses.dataclass(frozen=True, eq=False)
class Terms:
    """What values a contract, as arrays with one entry each.

    Attributes:
        spot: Price now.
        ahead: Forward price at expiry.
        strike: Price in the contract.
        years: Time until expiry.
        vol: Volatility per year.
        side: 1 for calls and -1 for puts.
        rate: Interest per year.
    """

    spot: np.ndarray
    ahead: np.ndarray
    strike: np.ndarray
    years: np.ndarray
    vol: np.ndarray
    side: np.ndarray
    rate: float

    @classmethod
    def of(cls, chain: pd.DataFrame, rate: float) -> "Terms":
        """Takes the columns of a table."""
        names = ("spot", "forward", "strike", "years", "iv", "side")
        return cls(*(chain[name].to_numpy(float) for name in names), rate)

    def _spread(self) -> np.ndarray:
        return self.vol * np.sqrt(self.years)

    def _high(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return (
                np.log(self.ahead / self.strike) / self._spread()
                + self._spread() / 2
            )

    def _density(self) -> np.ndarray:
        """Returns the discounted density that gamma, vega and theta share."""
        shrink = np.exp(-self.rate * self.years)
        return shrink * stats.norm.pdf(self._high())

    def gamma(self) -> np.ndarray:
        """Returns the change of delta per unit of the price."""
        with np.errstate(divide="ignore", invalid="ignore"):
            grown = self.ahead / self.spot
            return self._density() * grown**2 / (self.ahead * self._spread())

    def greeks(self) -> dict[str, np.ndarray]:
        """Returns how a price reacts to its causes.

        Delta and gamma are per unit of the underlying price, theta per
        calendar day, vega and rho per percentage point.
        """
        high, low = self._high(), self._high() - self._spread()
        shrink = np.exp(-self.rate * self.years)
        with np.errstate(divide="ignore", invalid="ignore"):
            paid = self.rate - np.log(self.ahead / self.spot) / self.years
            decay = self.ahead * self._density() * self.vol
            decay = decay / (2 * np.sqrt(self.years))
        asset = (
            self.side * shrink * self.ahead * stats.norm.cdf(self.side * high)
        )
        cash = (
            self.side * shrink * self.strike * stats.norm.cdf(self.side * low)
        )
        theta = -decay + paid * asset - self.rate * cash
        return {
            "delta": asset / self.spot,
            "gamma": self.gamma(),
            "theta_day": theta / _YEAR,
            "vega_1pt": self.ahead
            * self._density()
            * np.sqrt(self.years)
            / 100,
            "rho_1pt": self.years * cash / 100,
        }

    def ends_above(self, slope: np.ndarray) -> np.ndarray:
        """Returns the chance to end above the strike that the prices imply.

        Args:
            slope: Change of the volatility per unit of the strike.
        """
        low = self._high() - self._spread()
        tilt = self.ahead * stats.norm.pdf(self._high())
        chance = stats.norm.cdf(low) - tilt * np.sqrt(self.years) * slope
        return np.clip(chance, 0, 1)
