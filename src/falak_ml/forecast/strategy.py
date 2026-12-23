# SPDX-License-Identifier: SUL-1.0
"""Tells skill from luck in the results of a trading strategy."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _profits
from falak_ml.forecast import data as sources
from falak_ml.stats import dsr_pbo
from falak_ml.stats import pbo

_FEWEST = 20
# Splits of the days into halves need a few days in each of eight blocks.
_FEWEST_SPLIT = 40
_BEST_DAYS = 5
_CONVINCING = 0.95


@dataclasses.dataclass(frozen=True, eq=False)
class StrategyCheck:
    """What the results of one or several strategies prove.

    Attributes:
        table: One row per strategy, the best first. chance is the
            probability that its results are more than the luck of the best
            of all that were tried. needed counts the periods that would make
            it convincing, or is missing if it lost.
        days: Result of each strategy per period.
        tried: Number of strategies that luck could pick from.
        overfit: Share of splits in which the best strategy of one half of
            the time fell into the worse half of them in the other, or None.
        notes: How the table was read.
    """

    table: pd.DataFrame
    days: pd.DataFrame
    tried: int
    overfit: float | None
    notes: list[str]

    @property
    def convincing(self) -> bool:
        """Says whether luck is an unlikely explanation for the best one."""
        return bool(self.table["chance"][0] >= _CONVINCING)

    def report(self) -> str:
        """Explains the result in plain words."""
        best = self.table.iloc[0]
        lines = [
            _verdict(self.table, self.convincing),
            *_facts(best, self.tried),
        ]
        if self.overfit is not None:
            lines.append(
                f"- Picking the best of the {len(self.table)} on half of the "
                "time gave one of the worse ones in the other half in "
                f"{self.overfit:.0%} of the splits. Pure luck gives 50%."
            )
        lines += [f"- {note}" for note in self.notes]
        lines.append(
            "- This holds only if the results are after costs, and if the "
            "rules never saw these days. Count every idea you dropped too."
        )
        return "\n".join(lines)


def _verdict(table: pd.DataFrame, convincing: bool) -> str:
    best, count = table.iloc[0], len(table)
    name = f"{best.strategy}, the best of {count:,}," * (count > 1)
    name = name or "This strategy"
    if best["total"] <= 0:
        return f"{name} lost money, so there is no skill to prove."
    if convincing:
        return f"{name} did better than luck would explain."
    return f"{name} may only be lucky. Don't risk money on it yet."


def _facts(best: pd.Series, tried: int) -> list[str]:
    """Lists the numbers behind the verdict."""
    # 94.9% isn't 95% yet.
    chance = int(100 * best["chance"])
    ideas = "1 idea" if tried == 1 else f"{tried:,} ideas"
    lines = [
        f"- Chance that it is more than luck: {chance}%, after "
        f"{ideas} and {best.periods:,} periods. 95% is a usual bar.",
        f"- Sharpe ratio per year: {best.sharpe:.2f}. Worst fall from a "
        f"peak: {best.fall:,.4g}.",
    ]
    if best["total"] > 0 and best["without_best"] <= 0:
        lines.append(
            f"- Without its {_BEST_DAYS} best periods it would have made "
            "nothing."
        )
    if best["total"] > 0 and best["chance"] < _CONVINCING:
        lines.append(
            f"- It would take about {best.needed:,.0f} periods as good as "
            "these to be convincing."
        )
    return lines


def _measured(values: pd.Series, tried: int, yearly: float) -> dict:
    """Measures one strategy from its results per period."""
    exact = _profits.exact(values)
    spread = values.std()
    tau = dsr_pbo.periodicity_robust_tau(exact)
    # Results that follow each other prove less than independent ones.
    size = len(exact) / tau if tau else None
    chance = dsr_pbo.compute_dsr(exact, n_trials=tried, n_eff=size)
    needed = dsr_pbo.minimum_track_record(exact, n_trials=tried)
    path = np.append(0.0, values.cumsum())
    return {
        "strategy": values.name,
        "periods": len(values),
        "total": values.sum(),
        "sharpe": values.mean() / spread * np.sqrt(yearly) if spread else 0.0,
        "chance": float(chance) if values.sum() > 0 else 0.0,
        "needed": needed * float(tau or 1) if needed else np.nan,
        "fall": (np.maximum.accumulate(path) - path).max(),
        "without_best": values.sum() - values.nlargest(_BEST_DAYS).sum(),
    }


def check_strategy(
    data: sources.DataSource,
    *,
    returns: str | list[str] | None = None,
    date: str | None = None,
    tried: int = 1,
) -> StrategyCheck:
    """Estimates whether trading results are skill or luck.

    It takes results per day, the value of an account by day, or a list of
    trades in stocks, coins, futures, options or event contracts.

    Args:
        data: Table or file with one row per day or trade. Several columns of
            results are several strategies.
        returns: Columns with the results. Found by name if omitted.
        date: Column with the day a result was known, such as the exit.
        tried: Number of ideas you tried, including those that you dropped.
            It is at least the number of strategies in the table.

    Returns:
        The chance that the best strategy is more than luck, and its report.

    Raises:
        ValueError: If no column holds results, or there are too few days.
    """
    if tried < 1:
        raise ValueError("tried must be at least 1")
    days, notes = _profits.read(sources.read_data(data), returns, date)
    if len(days) < _FEWEST:
        raise ValueError(
            f"{len(days)} periods can't tell skill from luck. Bring at least "
            f"{_FEWEST}"
        )
    tried = max(tried, days.shape[1])
    years = (days.index[-1] - days.index[0]).days / 365.25
    yearly = (len(days) - 1) / years
    rows = [_measured(days[name], tried, yearly) for name in days]
    table = pd.DataFrame(rows).sort_values(
        ["chance", "sharpe"], ascending=False, ignore_index=True
    )
    overfit = None
    if days.shape[1] > 1 and len(days) >= _FEWEST_SPLIT:
        trials = [_profits.exact(days[name]) for name in days]
        overfit = float(pbo.compute_pbo_cscv(trials))
    return StrategyCheck(
        table, days.rename_axis("date").reset_index(), tried, overfit, notes
    )
