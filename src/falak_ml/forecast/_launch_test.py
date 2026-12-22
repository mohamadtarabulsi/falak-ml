# SPDX-License-Identifier: SUL-1.0
"""Test launch forecasts on later launches and learn from their errors."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _launch_data as launch_data
from falak_ml.forecast import _launch_models as launch_models
from falak_ml.tables import _encoding

# Launches needed to train on, and to test.
_TRAIN, _TESTED = 8, 4
_BLOCKS = 5
_FIRST = 0.4
# Share of its window for which the sales of a tested launch are known.
_KNOWN = 0.8
# Each period counts this much compared with the next one.
_FADE = 0.8
# Tried weights of a forecast, in average sales per period.
_WEIGHTS = (0.1, 0.25, 0.5, 1.0, 2.0)
# Fewest and most past launches behind a range.
_DONORS = (50, 200)


def _features(shop, columns, train, until: int):
    """Returns a function that turns products into model inputs."""
    encoder = _encoding.Encoder(columns).fit(shop.items.iloc[train])
    months = shop.months(until)

    def inputs(chosen):
        table = encoder.transform(shop.items.iloc[chosen])
        if months is None:
            return table
        angle = months[np.maximum(shop.start[chosen], 0)] * np.pi / 6
        return table.assign(
            **{"launch month 1": np.sin(angle), "launch month 2": np.cos(angle)}
        )

    return inputs


@dataclasses.dataclass(frozen=True, eq=False)
class Learned:
    """What was known about launches before some period.

    Attributes:
        rows: Positions of the launches.
        inputs: Function from positions to model inputs.
        curves: Sales by launch and time since launch, without the season.
        factor: Season per period.
    """

    rows: np.ndarray
    inputs: abc.Callable
    curves: np.ndarray
    factor: np.ndarray

    @classmethod
    def read(cls, shop, columns, until: int, length: int, skip=()):
        """Collects launches that were on sale for a while.

        Args:
            shop: All sales.
            columns: How to read each detail.
            until: First period that isn't known yet.
            length: Periods after a launch.
            skip: Positions of products to leave out.
        """
        factor = launch_data.season(shop, until, length)
        rows = np.flatnonzero((shop.start >= 0) & (shop.start < until))
        rows = np.setdiff1d(rows, skip)
        curves = shop.sales(rows, length, until)
        curves /= launch_data.windows(factor, shop.start[rows], length)
        used, curves = launch_data.complete(curves)
        rows = rows[used]
        inputs = _features(shop, columns, rows, until)
        return cls(rows, inputs, curves, factor)

    def predict(self, lineup: launch_models.Lineup, chosen) -> dict:
        """Returns the sales of each product by model, without the season."""
        return lineup.predict(
            self.inputs(self.rows), self.curves, self.inputs(chosen)
        )


@dataclasses.dataclass(frozen=True, eq=False)
class Tested:
    """Forecasts of past launches by models that had not seen them.

    Attributes:
        rows: Positions of the tested products.
        until: First period that was unknown when each was forecast.
        start: Launch period of each.
        sold: Sales by launch and time since launch, or NaN.
        factor: Season of the same periods, as estimated before the launch.
        expected: Forecasts by model, without the season.
        horizon: Periods that the scores cover.
    """

    rows: np.ndarray
    until: np.ndarray
    start: np.ndarray
    sold: np.ndarray
    factor: np.ndarray
    expected: dict[str, np.ndarray]
    horizon: int

    def board(self) -> pd.DataFrame:
        """Scores every model on the launches, the best one first."""
        sold = self.sold[:, : self.horizon]
        known, rows = np.isfinite(sold), []
        sold = np.where(known, sold, 0.0)
        total = max(sold.sum(), 1e-9)
        for name, values in self.expected.items():
            values = values * self.factor
            gap = np.where(known, values[:, : self.horizon], 0.0) - sold
            rows.append(
                {
                    "model": name,
                    "error": np.abs(gap.sum(axis=1)).sum() / total,
                    "error_per_period": np.abs(gap).sum() / total,
                    "bias": gap.sum() / total,
                }
            )
        table = pd.DataFrame(rows)
        return table.sort_values("error", kind="stable", ignore_index=True)

    def track(self, name: str) -> "Track":
        """Keeps the errors of one model."""
        expected = self.expected[name]
        plain = np.where(
            np.isfinite(self.sold), self.sold / self.factor, expected
        )
        return Track(plain, expected, self.horizon).tuned()

    def covered(self, name: str, level: float) -> tuple[int, int]:
        """Counts later launches whose total sales fell inside the range.

        The range of each launch comes from launches that were over before
        it was forecast.

        Args:
            name: Model.
            level: Share that the range should hold.

        Returns:
            Launches inside the range, and all that could be checked.
        """
        track, inside, checked = self.track(name), 0, 0
        for until in np.unique(self.until):
            donors = np.flatnonzero(self.start + self.horizon <= until)
            if len(donors) < _TRAIN:
                continue
            for row in np.flatnonzero(self.until == until):
                known = np.isfinite(self.sold[row, : self.horizon])
                draws = track.draws(
                    track.expected[row, : self.horizon], 0, donors
                )
                factor = self.factor[row, : self.horizon] * known
                low, high = bounds(draws @ factor, level)
                inside += (
                    low <= np.nansum(self.sold[row, : self.horizon]) <= high
                )
                checked += 1
        return inside, checked


def bounds(values: np.ndarray, level: float) -> np.ndarray:
    """Returns the middle range of some outcomes, along the first axis."""
    tail = (1 - level) / 2
    return np.quantile(values, [tail, 1 - tail], axis=0, method="weibull")


@dataclasses.dataclass(frozen=True, eq=False)
class Track:
    """How one model did on past launches.

    Attributes:
        sold: Sales by launch and time since launch, without the season.
        expected: Forecasts of the same.
        horizon: Periods to forecast.
        weight: Sales that a forecast counts for against real ones.
    """

    sold: np.ndarray
    expected: np.ndarray
    horizon: int
    weight: float = 0.0

    def tuned(self) -> "Track":
        """Chooses the weight that would have worked best on these launches.

        Every try updates the forecast at four ages and compares the total of
        the following periods. The root keeps large products from deciding
        alone.
        """
        oldest = self.sold.shape[1] - self.horizon
        ages = np.unique(np.linspace(1, oldest, 4).astype(int))
        losses = {}
        for weight in _WEIGHTS:
            track = dataclasses.replace(
                self, weight=max(weight * self.sold.mean(), 1e-9)
            )
            gaps = [track.gap(age) for age in ages if age > 0]
            losses[track] = np.sqrt(np.abs(gaps)).sum()
        return min(losses, key=losses.get)

    def gap(self, age: int) -> np.ndarray:
        """Returns the error of the total after some periods of sales."""
        window = slice(age, age + self.horizon)
        level = self.level(self.sold[:, :age], self.expected[:, :age])
        guess = level * self.expected[:, window].sum(axis=1)
        return guess - self.sold[:, window].sum(axis=1)

    def level(self, sold: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """Compares own sales so far with the forecast of the same periods.

        The forecast counts like some sales of its own (a gamma prior on a
        Poisson rate), so a few days change little and many days decide.

        Args:
            sold: Own sales by product and period, or NaN.
            expected: Forecast of the same.

        Returns:
            Factor for the forecast of each product.
        """
        fade = _FADE ** np.arange(sold.shape[1] - 1, -1, -1)
        known = np.isfinite(sold)
        seen = np.where(known, sold, 0.0) @ fade
        guess = np.where(known, expected, 0.0) @ fade
        return (self.weight + seen) / (self.weight + guess)

    def draws(self, wanted: np.ndarray, age: int, donors=None) -> np.ndarray:
        """Returns ways in which the sales of one product may unfold.

        Each is the complete course of a past launch of similar size, scaled
        by how far off its own forecast was. The third of all launches that
        is closest in size is used.

        Args:
            wanted: Expected sales per period, without the season.
            age: Periods that the product has been on sale.
            donors: Past launches to use. All by default.

        Returns:
            One row per past launch, with the expected sales as their mean.
        """
        donors = np.arange(len(self.sold)) if donors is None else donors
        window = slice(age, age + self.horizon)
        level = self.level(self.sold[donors, :age], self.expected[donors, :age])
        guess = level * self.expected[donors, window].sum(axis=1)
        guess = np.maximum(guess, 1e-9)
        apart = np.abs(np.log(guess / max(wanted.sum(), 1e-9)))
        count = np.clip(len(donors) // 3, *_DONORS)
        near = np.argsort(apart, kind="stable")[:count]
        course = self.sold[donors[near], window] / guess[near][:, None]
        usual = course.mean(axis=0)
        scale = np.divide(wanted, usual, out=wanted * 0, where=usual > 0)
        return course * scale


def _blocks(shop: launch_data.Shop, length: int) -> list[tuple]:
    """Splits past launches into blocks that are tested one after another."""
    rows = np.flatnonzero((shop.start >= 0) & (shop.start + length <= shop.now))
    sold = shop.sales(rows, length, shop.now)
    rows = rows[np.isfinite(sold).mean(axis=1) >= _KNOWN]
    rows = rows[np.argsort(shop.start[rows], kind="stable")]
    # The first block needs launches that have been on sale for a while.
    seen = np.append(shop.start[rows[_TRAIN - 1 :]], shop.now)[0]
    first = seen + int(np.ceil(launch_data.SEEN * length))
    tested = rows[int(len(rows) * _FIRST) :]
    tested = tested[shop.start[tested] >= first]
    if len(tested) < _TESTED:
        raise ValueError(
            f"Only {len(rows)} earlier launches have {length} periods of "
            f"sales, and {len(tested)} of them started after others to learn "
            "from. Pass a smaller horizon or a longer history. Periods without "
            "a row count as unknown: if they mean no sales, add rows with "
            "zeros first"
        )
    start = shop.start[tested]
    cuts = np.linspace(0, len(tested), _BLOCKS + 1)[:-1].astype(int)
    cuts = np.unique(start[cuts])
    block = np.searchsorted(cuts, start, side="right")
    return [
        (int(until), tested[block == number])
        for number, until in enumerate(cuts, start=1)
    ]


def compare(shop, columns, lineup, horizon: int, length: int) -> Tested:
    """Forecasts blocks of past launches from what was known before each.

    Args:
        shop: All sales.
        columns: How to read each detail.
        lineup: Models to compare.
        horizon: Periods that the scores cover.
        length: Periods after a launch to keep, at least the horizon.

    Returns:
        The forecasts beside what was sold.
    """
    parts = []
    for until, rows in _blocks(shop, length):
        learned = Learned.read(shop, columns, until, length)
        parts.append(
            (
                rows,
                np.full(len(rows), until),
                shop.start[rows],
                shop.sales(rows, length, shop.now),
                launch_data.windows(learned.factor, shop.start[rows], length),
                learned.predict(lineup, rows),
            )
        )
    *arrays, expected = zip(*parts)
    names = expected[0]
    return Tested(
        *(np.concatenate(array) for array in arrays),
        {
            name: np.concatenate([part[name] for part in expected])
            for name in names
        },
        horizon,
    )
