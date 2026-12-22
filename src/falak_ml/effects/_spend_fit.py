# SPDX-License-Identifier: SUL-1.0
"""Fits the spend model and tests it on later periods."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _spend_design
from falak_ml.effects import _spend_sampler

MODELS = {
    "plain_line": "Sales against spend with one straight line per channel",
    "no_effect": "Trend and seasons alone, as if spend did nothing",
    "straight": "Delayed effect that never saturates",
    "curves": "Delayed effect that saturates as spend grows",
}
# Width of the assumed effect of all channels, as a share of sales.
_ASSUMED = 0.4
_NORMAL_90 = 1.6448536269514722


@dataclasses.dataclass(frozen=True, eq=False)
class Data:
    """Checked numbers of one spend table.

    Attributes:
        dates: One date per period.
        days: Length of a period.
        channels: Name of each channel.
        spend: One row per period and one column per channel.
        sales: Sales per period.
        controls: Other known influences.
        known: Lowest and highest return by channel, from experiments.
    """

    dates: pd.DatetimeIndex
    days: float
    channels: tuple[str, ...]
    spend: np.ndarray
    sales: np.ndarray
    controls: np.ndarray
    known: dict[str, tuple[float, float]]

    def __len__(self) -> int:
        return len(self.sales)


@dataclasses.dataclass(frozen=True, eq=False)
class Fit:
    """Explanations of the sales in the units of the table.

    Attributes:
        size: Average sales per period that each channel adds, per draw.
        full: Sales per period that a channel could add at most, per draw.
        half: Spend per period that brings half of that, per draw.
        bend: Steepness of the first bit of spend, per draw.
        paths: Average sales added per period and channel.
        assumed: Spread of the size before seeing the sales.
        noise: Typical sales per period that stay unexplained.
    """

    size: np.ndarray
    full: np.ndarray
    half: np.ndarray
    bend: np.ndarray
    paths: np.ndarray
    assumed: np.ndarray
    noise: float

    def adds(self, spend: np.ndarray) -> np.ndarray:
        """Returns sales added per period at steady spend, per draw."""
        return self.full * _spend_design.reached(spend, self.half, self.bend)

    def next_return(self, spend: np.ndarray) -> np.ndarray:
        """Returns sales added by one more unit of spend, per draw."""
        share = _spend_design.reached(spend, self.half, self.bend)
        return self.full * self.bend * share * (1 - share) / spend


def _beliefs(data: Data, rows: int, scale: float) -> _spend_sampler.Beliefs:
    """Assumes similar returns everywhere unless an experiment says more."""
    spend = data.spend[:rows].mean(axis=0)
    usual = _ASSUMED * abs(data.sales[:rows].mean()) / spend.sum()
    center, spread = np.zeros(len(spend)), usual * spend
    for index, name in enumerate(data.channels):
        if name in data.known:
            low, high = data.known[name]
            center[index] = (low + high) / 2 * spend[index]
            spread[index] = (high - low) / 2 / _NORMAL_90 * spend[index]
    measured = np.array([name in data.known for name in data.channels])
    return _spend_sampler.Beliefs(center / scale, spread / scale, measured)


def _base(data: Data, plain: bool) -> _spend_design.Baseline:
    if plain:
        return _spend_design.Baseline(np.ones((len(data), 1)), np.array([1e6]))
    return _spend_design.baseline(data.dates, data.days, data.controls)


def fit(data: Data, model: str, rows: int | None = None) -> Fit:
    """Explains the first rows of sales and extends the paths to all rows."""
    rows = len(data) if rows is None else rows
    plain = model == "plain_line"
    options = _spend_design.shapes(
        data.days, curved=model == "curves", delayed=not plain
    )
    raw = np.hstack(
        [_spend_design.responses(spend, options) for spend in data.spend.T]
    )
    scaling = raw[:rows].mean(axis=0)
    columns = raw / scaling
    sales = data.sales[:rows]
    center, scale = sales.mean(), sales.std()
    base = _base(data, plain)
    beliefs = _beliefs(data, rows, scale)
    draws = _spend_sampler.draw(
        columns[:rows],
        (sales - center) / scale,
        _spend_design.Baseline(base.values[:rows], base.freedom),
        options,
        beliefs,
        quick=rows < len(data),
    )
    size = draws.size * scale
    channels = np.arange(size.shape[1])
    chosen = draws.shape + channels * len(options)
    levels = np.array([_spend_design.usual(spend) for spend in data.spend.T])
    weights = np.zeros((columns.shape[1], len(channels)))
    for channel in channels:
        np.add.at(
            weights[:, channel],
            chosen[:, channel],
            size[:, channel] / len(size),
        )
    return Fit(
        size,
        size / scaling[chosen],
        options.half[draws.shape] * levels,
        options.bend[draws.shape],
        columns @ weights,
        beliefs.spread * scale,
        float(np.median(draws.noise) * scale),
    )


def _expected(data: Data, model: str, rows: int) -> np.ndarray:
    """Predicts every period from the first rows of sales alone."""
    base = _base(data, model == "plain_line")
    added = np.zeros(len(data))
    if model != "no_effect":
        added = fit(data, model, rows).paths.sum(axis=1)
    scale = data.sales[:rows].std()
    goal = (data.sales - added)[:rows] / scale
    seen = base.values[:rows]
    square = seen.T @ seen + np.diag(1 / base.freedom)
    return added + scale * base.values @ np.linalg.solve(square, seen.T @ goal)


def later(data: Data, models: list[str], blocks: int = 3) -> pd.DataFrame:
    """Scores each model on blocks of periods after its training data."""
    size = max(4, len(data) // 10)
    errors: dict[str, list] = {name: [] for name in models}
    for block in range(blocks, 0, -1):
        start = len(data) - block * size
        for name in models:
            found = _expected(data, name, start)[start : start + size]
            errors[name].append(data.sales[start : start + size] - found)
    rows = [
        {
            "model": name,
            "rmse": float(np.sqrt(np.mean(np.concatenate(parts) ** 2))),
            "mae": float(np.mean(np.abs(np.concatenate(parts)))),
        }
        for name, parts in errors.items()
    ]
    return pd.DataFrame(rows).sort_values("rmse", ignore_index=True)
