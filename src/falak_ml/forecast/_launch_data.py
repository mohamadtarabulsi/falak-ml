# SPDX-License-Identifier: SUL-1.0
"""Arrange the sales of every product by the time since its launch."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _frequencies
from falak_ml.forecast.data import read_data
from falak_ml.forecast.panel import _calendar, _series_ids, _timestamps
from falak_ml.tables import _columns

UNKNOWN = -1
# A product that sells in a share p of all periods was probably there before
# its first sale, unless p times the empty periods before it reaches this.
_SURE = 3.0
# Products and rounds that are enough for the calendar effects.
_SAMPLE = 500
_ROUNDS = 6
_YEAR = pd.Timedelta(days=364)
# Share of the window a launch must have been on sale to learn from it.
SEEN = 0.25


@dataclasses.dataclass(frozen=True, eq=False)
class Shop:
    """Sales and product details on one calendar.

    Attributes:
        ids: Every product, sold or not.
        items: Details per product, in the order of ids.
        code: Product position of each sales row.
        place: Period of each sales row.
        sold: Units of each sales row, or NaN.
        start: Launch period per product. UNKNOWN if it was sold before the
            data starts.
        now: First period without sales, in which forecasts begin.
        dates: Every period, long enough for all forecasts.
        freq: Calendar of the sales.
    """

    ids: pd.Index
    items: pd.DataFrame
    code: np.ndarray
    place: np.ndarray
    sold: np.ndarray
    start: np.ndarray
    now: int
    dates: pd.Index
    freq: str | int

    @property
    def whole(self) -> bool:
        """Tells whether sales come in whole units."""
        return not (self.sold[np.isfinite(self.sold)] % 1).any()

    def months(self, until: int) -> np.ndarray | None:
        """Returns the month of every period, if a year of data shows it."""
        if not isinstance(self.dates, pd.DatetimeIndex):
            return None
        if self.dates[until - 1] - self.dates[0] < _YEAR:
            return None
        return self.dates.month.to_numpy() - 1

    def sales(self, chosen: np.ndarray, length: int, until: int) -> np.ndarray:
        """Returns sales by product and periods since launch.

        Args:
            chosen: Positions of products with a known launch.
            length: Periods after the launch.
            until: First period that isn't known yet.

        Returns:
            One row per product, with NaN for unknown sales.
        """
        row = np.full(len(self.ids), UNKNOWN)
        row[chosen] = np.arange(len(chosen))
        age = self.place - self.start[self.code]
        used = (row[self.code] >= 0) & (age >= 0) & (age < length)
        used &= self.place < until
        result = np.full((len(chosen), length), np.nan)
        result[row[self.code[used]], age[used]] = self.sold[used]
        return result


def _table(data, names: list[str], kind: str) -> pd.DataFrame:
    """Loads a table and checks that it has rows and the needed columns."""
    frame = read_data(data)
    missing = [name for name in names if name not in frame]
    if missing:
        raise ValueError(f"The {kind} table needs the columns {missing}")
    if frame.empty:
        raise ValueError(f"The {kind} table has no rows")
    return frame


def _sales(data, freq) -> tuple[pd.DataFrame, str | int]:
    """Loads and checks the rows of the sales table."""
    frame = _table(data, ["unique_id", "ds", "y"], "sales")
    frame = pd.DataFrame(
        {"unique_id": _series_ids(frame), "ds": frame["ds"], "y": frame["y"]}
    )
    if freq is None and pd.api.types.is_integer_dtype(frame["ds"]):
        freq = 1
    if not isinstance(freq, int):
        frame["ds"] = _timestamps(frame["ds"])
    frame["y"] = pd.to_numeric(frame["y"]).astype(float)
    frame = frame.sort_values(["unique_id", "ds"], ignore_index=True)
    twice = frame.duplicated(["unique_id", "ds"])
    if twice.any():
        key, date = frame.loc[twice, ["unique_id", "ds"]].iloc[0]
        raise ValueError(
            f"{key} has two rows for {date}. Add them up first with "
            'clean_data(sales, combine="sum")'
        )
    if (frame["y"] < 0).any():
        raise ValueError(
            "Sales below zero, such as returns, can't be used. Set them to 0"
        )
    codes = pd.factorize(frame["unique_id"])[0]
    return frame, freq or calendar.usual(frame["ds"], codes)


def products(data) -> pd.DataFrame:
    """Loads a table of products and their details, indexed by product."""
    if data is None:
        return pd.DataFrame(index=pd.Index([], name="unique_id"))
    frame = _table(data, ["unique_id"], "product")
    frame = _columns.convert(frame.assign(unique_id=_series_ids(frame)))
    frame = frame.astype({"unique_id": str}).set_index("unique_id")
    if frame.index.duplicated().any():
        twice = frame.index[frame.index.duplicated()][0]
        raise ValueError(f"The product table has two rows for {twice}")
    return frame


def _first_sales(code, place, sold, count: int) -> np.ndarray:
    """Returns the first period with a sale, or the next one without any.

    A first sale soon after the data starts says little about the launch.
    """
    sale = sold > 0
    begin = np.full(count, place.max() + 1)
    np.minimum.at(begin, code[sale], place[sale])
    later = np.isfinite(sold) & (place >= begin[code])
    rows = np.bincount(code[later], minlength=count)
    share = np.bincount(code[sale], minlength=count) / np.maximum(rows, 1)
    unsure = (rows > 0) & (begin * share < _SURE)
    return np.where(unsure, UNKNOWN, begin)


def _timeline(first, count: int, launch: pd.Series, length: int, freq):
    """Lists the known periods and all that a forecast can reach."""
    given = launch.dropna()
    if isinstance(freq, int):
        last = (
            max(count, *((given - first) // freq + 1)) if len(given) else count
        )
        return pd.Index(first + np.arange(last + 2 * length + 1) * freq)
    if len(given) and given.max() > first:
        offset = _frequencies.rule(freq)
        count = max(count, len(pd.date_range(first, given.max(), freq=offset)))
    return _calendar(first, count + 2 * length + 1, freq)


def _launches(details: pd.DataFrame, freq) -> pd.Series:
    """Returns the period of each launch date that is given."""
    if "launch" not in details:
        return pd.Series(np.nan, details.index)
    launch = details["launch"]
    # Files hold empty text for a missing date.
    launch = launch.mask(launch.astype("string").str.strip() == "")
    given = launch.dropna()
    if isinstance(freq, int):
        return launch
    return calendar.label(_timestamps(given), freq).reindex(launch.index)


def _placed(launch: pd.Series, dates: pd.Index) -> np.ndarray:
    """Finds launch dates on the calendar. Earlier ones become UNKNOWN."""
    given = launch.notna().to_numpy()
    result = np.full(len(launch), UNKNOWN)
    result[given] = dates.get_indexer(launch[given])
    return result


def add(shop: Shop, details: pd.DataFrame, length: int) -> Shop:
    """Adds products without any sales.

    Args:
        shop: Products so far.
        details: Details and optional launch dates, indexed by product. A
            product without a date, or with one in the past, starts now.
        length: Periods to forecast after a launch.

    Returns:
        A shop in which the new products come last.
    """
    launch = _launches(details, shop.freq)
    dates = _timeline(shop.dates[0], shop.now, launch, length, shop.freq)
    start = np.maximum(_placed(launch, dates), shop.now)
    rows = details.reindex(columns=shop.items.columns)
    return dataclasses.replace(
        shop,
        ids=shop.ids.append(details.index),
        items=pd.concat([shop.items, rows], ignore_index=True),
        start=np.append(shop.start, start),
        dates=max(dates, shop.dates, key=len),
    )


def read(sales, items, length: int, freq) -> Shop:
    """Reads both tables and finds out when each product was launched.

    Args:
        sales: Table or file with unique_id, ds and y.
        items: Table or file with unique_id, details and optional launch.
        length: Periods to forecast after a launch.
        freq: Calendar of the sales, or None to work it out.

    Returns:
        Everything that is known about each product.
    """
    frame, freq = _sales(sales, freq)
    details = products(items)
    ids = pd.Index(frame["unique_id"].unique())
    place = calendar.places(frame["ds"], freq).to_numpy()
    place, now = place - place.min(), int(np.ptp(place)) + 1
    code, sold = ids.get_indexer(frame["unique_id"]), frame["y"].to_numpy()
    known = details.reindex(ids)
    launch = _launches(known, freq)
    dates = _timeline(frame["ds"].min(), now, launch, length, freq)
    start = _first_sales(code, place, sold, len(ids))
    given = launch.notna().to_numpy()
    start[given] = _placed(launch, dates)[given]
    known = known.drop(columns="launch", errors="ignore")
    shop = Shop(
        ids,
        known.reset_index(drop=True),
        code,
        place,
        sold,
        start,
        now,
        dates,
        freq,
    )
    return add(shop, details.loc[details.index.difference(ids)], length)


def season(shop: Shop, until: int, length: int) -> np.ndarray:
    """Estimates how much each period of the calendar sells.

    Sales are the product of a level per item, the time since launch, the
    weekday and the month. Raising each factor in turn until its total fits
    (iterative proportional fitting) gives the Poisson estimate, and keeps a
    launch before Christmas from looking like a better product.

    Args:
        shop: All sales.
        until: First period that isn't known yet.
        length: Periods after which a product counts as established.

    Returns:
        One factor per period, around one.
    """
    names = np.random.default_rng(0).permutation(len(shop.ids))[:_SAMPLE]
    used = np.isin(shop.code, names) & (shop.place < until)
    used &= np.isfinite(shop.sold) & (shop.place >= shop.start[shop.code])
    code, place, sold = shop.code[used], shop.place[used], shop.sold[used]
    start = shop.start[code]
    age = np.where(start == UNKNOWN, length, place - start)
    groups = [code, np.minimum(age, length)]
    every, cycle = np.arange(len(shop.dates)), calendar.short_cycle(shop.freq)
    kinds = [every % cycle] if cycle > 1 else []
    months = shop.months(until)
    if months is not None:
        kinds.append(months)
    groups += [kind[place] for kind in kinds]
    factors = [np.ones(int(group.max(initial=0)) + 1) for group in groups]
    for _ in range(_ROUNDS):
        for number, group in enumerate(groups):
            others = np.ones(len(sold))
            for other, factor in zip(groups, factors):
                others *= factor[other] if other is not group else 1.0
            size = len(factors[number])
            wanted = np.bincount(group, sold, size)
            usual = np.bincount(group, others, size)
            factors[number] = np.divide(
                wanted, usual, out=np.ones(size), where=usual > 0
            )
    result = np.ones(len(every))
    for kind, factor in zip(kinds, factors[2:]):
        result *= _around_one(factor, int(kind.max()) + 1)[kind]
    return result


def windows(factor: np.ndarray, first: np.ndarray, length: int) -> np.ndarray:
    """Returns the numbers of consecutive periods, one row per start."""
    return factor[np.asarray(first)[:, None] + np.arange(length)]


def _around_one(factor: np.ndarray, size: int) -> np.ndarray:
    """Scales factors to an average of one. Unseen ones are average."""
    full = np.ones(size)
    seen = factor > 0
    full[: len(factor)][seen] = factor[seen] / factor[seen].mean()
    return np.maximum(full, 0.05)


def complete(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fills in the periods that a launch has not reached yet.

    Args:
        curves: Sales by product and time since launch, without the season.

    Returns:
        Which launches were on sale for long enough, and their curves. A gap
        gets the average curve at the level of the product.
    """
    known = np.isfinite(curves)
    used = known.mean(axis=1) >= SEEN
    curves, known = curves[used], known[used]
    count = known.sum(axis=0)
    values = np.where(known, curves, 0.0)
    usual = values.sum(axis=0) / np.maximum(count, 1)
    usual = np.where(count > 0, usual, usual[count > 0].mean())
    prior = SEEN * usual.sum()
    level = (values.sum(axis=1) + prior) / np.maximum(
        known @ usual + prior, 1e-9
    )
    return used, np.where(known, values, level[:, None] * usual)
