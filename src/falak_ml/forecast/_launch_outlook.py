# SPDX-License-Identifier: SUL-1.0
"""Forecast new products, and products that have only just been launched."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _demand_paths
from falak_ml.forecast import _launch_data as launch_data
from falak_ml.forecast import _launch_models as launch_models
from falak_ml.forecast import _launch_test as launch_test


@dataclasses.dataclass(frozen=True, eq=False)
class Outlook:
    """What to expect from one product.

    Attributes:
        row: Position of the product.
        first: Period in which the forecast starts.
        expected: Expected sales per period.
        draws: Possible sales by sample and period.
    """

    row: int
    first: int
    expected: np.ndarray
    draws: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False)
class Planner:
    """The best model with its test results.

    Attributes:
        shop: All sales and products.
        columns: How to read each detail.
        lineup: Models that were compared.
        tested: Their forecasts of past launches.
        model: Name of the model in use.
        horizon: Periods to forecast.
    """

    shop: launch_data.Shop
    columns: tuple
    lineup: launch_models.Lineup
    tested: launch_test.Tested
    model: str
    horizon: int

    @property
    def length(self) -> int:
        """Returns the periods after a launch that were compared."""
        return self.tested.sold.shape[1]

    def _learned(self, skip=()) -> launch_test.Learned:
        return launch_test.Learned.read(
            self.shop, self.columns, self.shop.now, self.length, skip
        )

    def outlooks(self, rows: np.ndarray) -> list[Outlook]:
        """Forecasts some products, in the order of the table."""
        shop, track = self.shop, self.tested.track(self.model)
        lineup, found = self.lineup.only(self.model), {}
        sold = shop.start[rows] < shop.now
        # The own sales of a product must not teach the model as well.
        for chosen, skip in ((rows[~sold], ()), (rows[sold], rows[sold])):
            if len(chosen) == 0:
                continue
            learned = self._learned(skip)
            curves = learned.predict(lineup, chosen)[self.model]
            season = launch_data.windows(
                learned.factor, shop.start[chosen], self.length
            )
            own = shop.sales(chosen, self.length, shop.now) / season
            for row, *values in zip(chosen, curves, season, own):
                found[row] = self._outlook(track, row, *values)
        return [found[row] for row in rows]

    def _outlook(self, track, row, usual, season, sold) -> Outlook:
        """Combines the forecast of one launch with its sales so far."""
        start = int(self.shop.start[row])
        age = max(self.shop.now - start, 0)
        window = slice(age, age + self.horizon)
        level = track.level(sold[None, :age], usual[None, :age])
        expected = level * usual[window]
        draws = track.draws(expected, age) * season[window]
        draws = _demand_paths.nonnegative(
            np.cumsum(draws, axis=1)[None], self.shop.whole
        )[0]
        return Outlook(row, start + age, expected * season[window], draws)

    def similar(self, rows: np.ndarray, count: int) -> pd.DataFrame:
        """Lists the past launches that a forest finds most alike."""
        shop, learned = self.shop, self._learned()
        weight = launch_models.alike(
            learned.inputs(learned.rows), learned.curves, learned.inputs(rows)
        )
        weight[rows[:, None] == learned.rows] = 0
        best = np.argsort(-weight, axis=1, kind="stable")[:, :count]
        sold = shop.sales(learned.rows, self.horizon, shop.now)
        launch = shop.dates[shop.start[learned.rows]]
        return pd.DataFrame(
            {
                "unique_id": shop.ids[rows].repeat(best.shape[1]),
                "similar": shop.ids[learned.rows[best.ravel()]],
                "weight": np.take_along_axis(weight, best, 1).ravel(),
                "launch": launch[best.ravel()],
                "sold": np.nansum(sold, axis=1)[best.ravel()],
            }
        )


def table(shop, outlooks: list[Outlook], level: float) -> pd.DataFrame:
    """Adds up the forecast of each product."""
    rows = np.array([outlook.row for outlook in outlooks])
    ranges = np.array(
        [launch_test.bounds(one.draws.sum(axis=1), level) for one in outlooks]
    )
    sold = np.bincount(shop.code, np.nan_to_num(shop.sold), len(shop.ids))
    return pd.DataFrame(
        {
            "unique_id": shop.ids[rows],
            "launch": shop.dates[shop.start[rows]],
            "periods_on_sale": np.maximum(shop.now - shop.start[rows], 0),
            "sold": sold[rows],
            "expected": [one.expected.sum() for one in outlooks],
            "lower": ranges[:, 0],
            "upper": ranges[:, 1],
        }
    )


def future(shop, outlooks: list[Outlook], level: float, model: str):
    """Lists the forecast of each product by period."""
    parts = []
    for one in outlooks:
        lower, upper = launch_test.bounds(one.draws, level)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": shop.ids[one.row],
                    "ds": shop.dates[one.first :][: len(one.expected)],
                    "model": model,
                    "prediction": one.expected,
                    "lower": lower,
                    "upper": upper,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def paths(shop, outlooks: list[Outlook], horizon: int) -> pd.DataFrame:
    """Lists possible sales from today on, with zeros before a launch."""
    parts, dates = [], shop.dates[shop.now : shop.now + horizon]
    for one in outlooks:
        wait = min(one.first - shop.now, horizon)
        draws = np.pad(one.draws, ((0, 0), (wait, 0)))[:, :horizon]
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": shop.ids[one.row],
                    "ds": np.tile(dates, len(draws)),
                    "sample": np.repeat(np.arange(len(draws)), horizon),
                    "prediction": draws.ravel(),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)
