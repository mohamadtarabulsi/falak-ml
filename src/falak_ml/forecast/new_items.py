# SPDX-License-Identifier: SUL-1.0
"""Forecast products that have few sales of their own, or none yet."""

from collections import abc
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from falak_ml.forecast import _launch_data as launch_data
from falak_ml.forecast import _launch_models as launch_models
from falak_ml.forecast import _launch_outlook as launch_outlook
from falak_ml.forecast import _launch_report as launch_report
from falak_ml.forecast import _launch_test as launch_test
from falak_ml.forecast import _validation
from falak_ml.forecast import objects
from falak_ml.forecast.data import DataSource
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _table_leaks


@dataclasses.dataclass(frozen=True, eq=False)
class NewItemForecast:
    """Forecasts of new products.

    Attributes:
        table: One row per product with the total over the horizon. See
            docs/new-products.md for the columns.
        future: The forecast by period with its range.
        notes: Sentences on anything that was assumed or left out.
    """

    table: pd.DataFrame
    future: pd.DataFrame
    notes: tuple[str, ...]
    _planner: launch_outlook.Planner = dataclasses.field(repr=False)
    _outlooks: list = dataclasses.field(repr=False)
    _level: float

    @classmethod
    def _make(cls, planner, rows, level: float) -> "NewItemForecast":
        outlooks = planner.outlooks(rows)
        return cls(
            launch_outlook.table(planner.shop, outlooks, level),
            launch_outlook.future(planner.shop, outlooks, level, planner.model),
            launch_report.notes(planner, rows),
            planner,
            outlooks,
            level,
        )

    def leaderboard(self) -> pd.DataFrame:
        """Compares the models on past launches that they had not seen.

        Returns:
            One row per model, the best one first. error is the average miss
            of the total over the horizon, as a share of what was sold.
        """
        return self._planner.tested.board()

    def report(self) -> str:
        """Explains the forecast in plain sentences."""
        return launch_report.explain(
            self._planner, self.table, self.notes, self._level
        )

    def __str__(self):
        return self.report()

    def predict(self, items: DataSource) -> "NewItemForecast":
        """Forecasts more new products without comparing the models again.

        Args:
            items: Products without sales, with the same details as before.

        Returns:
            The forecasts of these products alone.
        """
        planner = self._planner
        details = launch_data.products(items)
        known = details.index.intersection(planner.shop.ids)
        if len(known):
            raise ValueError(f"{known[0]} was already there. Pass new products")
        missing = planner.shop.items.columns.difference(details.columns)
        if len(missing):
            raise ValueError(
                f"The product table needs the columns {[*missing]}"
            )
        shop = launch_data.add(planner.shop, details, planner.horizon)
        planner = dataclasses.replace(planner, shop=shop)
        rows = np.arange(len(shop.ids) - len(details), len(shop.ids))
        return self._make(planner, rows, self._level)

    def similar(self, count: int = 5) -> pd.DataFrame:
        """Lists past launches with similar details, the closest first.

        Args:
            count: Launches per new product.

        Returns:
            The weight that a random forest gives each launch, its date and
            its sales over the horizon.
        """
        if not self._planner.columns:
            raise ValueError("Similar launches need a table with details")
        rows = np.array([one.row for one in self._outlooks])
        count = _validation.positive(count, "count")
        return self._planner.similar(rows, count)

    def paths(self) -> pd.DataFrame:
        """Returns possible sales from today on, for forecast.order_plan.

        Returns:
            Rows with unique_id, ds, sample and prediction. Periods before a
            launch hold zeros.
        """
        planner = self._planner
        return launch_outlook.paths(
            planner.shop, self._outlooks, planner.horizon
        )

    def save(self, path: str | Path) -> None:
        """Stores the forecasts and what predict needs in one file."""
        objects.save_object(self, path)

    @classmethod
    def load(
        cls, path: str | Path, *, trusted: bool = False
    ) -> "NewItemForecast":
        """Opens saved forecasts.

        Args:
            path: File written by save.
            trusted: Confirms that you trust whoever wrote the file, as it
                holds Python objects that can run code.
        """
        result = objects.load_object(path, trusted=trusted)
        if not isinstance(result, cls):
            raise ValueError("Expected a saved NewItemForecast")
        return result


def _check_leaks(shop, columns, length: int) -> None:
    """Warns about a detail that was filled in after the first sales."""
    learned = launch_test.Learned.read(shop, columns, shop.now, length)
    total = learned.curves.sum(axis=1)
    if np.ptp(total) > 0:
        answers = _answers.Answers("regression", "rmse")
        inputs = learned.inputs(learned.rows)
        _table_leaks.check(inputs, total, answers, "sales after launch")


def forecast_new_items(
    sales: DataSource,
    items: DataSource | None,
    horizon: int,
    *,
    models: str | abc.Sequence[str] | abc.Mapping | None = None,
    freq: str | int | None = None,
    level: float = 0.8,
    roles: abc.Mapping[str, str] | None = None,
) -> NewItemForecast:
    """Forecasts new products from how earlier ones started.

    Learns from the first sales of every earlier launch, compares models on
    the later launches and uses the best one. Products that are in items but
    not in sales are forecast from their launch on. Products launched up to
    one horizon ago are forecast too, and their own sales gradually take over.

    Args:
        sales: Past sales with unique_id, ds and y. A period without a row, or
            with a blank y, counts as unknown.
        items: One row per product, old and new, with unique_id and details
            such as category, brand or price. An optional column launch holds
            the first day of sale. Without it a new product starts now, and an
            old one started with its first sale. None if nothing is known.
        horizon: Periods to forecast.
        models: Names from new_item_models(), or a mapping from names to your
            own scikit-learn regressors or functions. The averages of all
            launches and of the category are always compared as well.
        freq: Calendar of the sales, such as "D" or "W-SUN". Found by default.
        level: Share of launches that each range should hold.
        roles: Use of a detail, if the detected one is wrong: number, category,
            date, text or ignored.

    Returns:
        Forecasts with ranges, the comparison of the models and a report.

    Raises:
        ValueError: If there are no new products or too few earlier launches.
    """
    horizon = _validation.positive(horizon, "horizon")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1, such as 0.8")
    shop = launch_data.read(sales, items, horizon, freq)
    rows = np.flatnonzero(shop.start >= max(shop.now - horizon, 0))
    if len(rows) == 0:
        raise ValueError(
            "Found no new products. Add rows to items for products without "
            f"sales. Any product launched over {horizon} periods ago has "
            "enough sales for forecast.auto"
        )
    columns = ()
    if len(shop.items.columns):
        columns = _columns.inspect(shop.items, roles or {})
    length = horizon + max(shop.now - int(shop.start[rows].min()), 0)
    lineup = launch_models.Lineup.read(models, bool(columns))
    tested = launch_test.compare(shop, columns, lineup, horizon, length)
    if columns:
        _check_leaks(shop, columns, length)
    planner = launch_outlook.Planner(
        shop,
        columns,
        lineup,
        tested,
        tested.board()["model"].iloc[0],
        horizon,
    )
    # pylint: disable-next=protected-access
    return NewItemForecast._make(planner, rows, level)


def new_item_models() -> pd.DataFrame:
    """Lists the models of forecast_new_items.

    Returns:
        Name, description, the extra to install, and whether the model is
        compared by default.
    """
    return launch_models.catalog()
