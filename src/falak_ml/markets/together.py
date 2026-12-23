# SPDX-License-Identifier: SUL-1.0
"""Tells how several prices move together and which pairs belong together."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import linalg

from falak_ml.forecast import data as sources
from falak_ml.markets import _gaps
from falak_ml.markets import _price_columns

_FEWEST = 300
_WINDOW = 60
_MOST = 60
# Share of days that a price may lack before it is left out.
_BLANK = 0.2
_RIDGE = 1e-8
_SHOWN = 5
_ODD = 0.95


@dataclasses.dataclass(frozen=True, eq=False)
class PricesTogether:
    """How several prices move together.

    Attributes:
        days: One row per step. common is the share of all movement that comes
            from the strongest force over the last 60 steps (Kritzman and
            others 2011). oddness tells how unusual the moves of the step were
            together, given all steps before (Kritzman and Li 2010).
        likeness: Correlation of the moves of each two prices.
        pairs: One row per pair, the surest first. ratio is the percent that
            the first moves with one percent of the second, half_life the steps
            until half of a gap is gone, now the gap today and usual its usual
            size. holds marks pairs whose gap also closed in the later part.
        prices: Prices that were compared.
        mix: Usual move of an equal mix and of a single price.
        notes: What was left out.
    """

    days: pd.DataFrame
    likeness: pd.DataFrame
    pairs: pd.DataFrame
    prices: pd.DataFrame
    mix: tuple[float, float]
    notes: tuple[str, ...]

    def report(self) -> str:
        """Explains the result in plain sentences."""
        count, last = self.prices.shape[1], self.prices.index[-1]
        last = last.date() if last == last.normalize() else last
        lines = [
            f"{count} prices over {len(self.prices):,} steps until {last}.",
            "",
            "How they move together:",
            *self._common(),
            *self._ends(),
            "",
            "Pairs whose gap closes again:",
            *self._pairs(),
            "",
            "What this rests on:",
            *(f"- {note}" for note in self.notes),
            "- Relations come from the first 60% of the steps, and pairs are "
            "judged by the rest. Of all the pairs named, about one in 20 is "
            "still luck.",
            "- A pair can part for good, such as after a merger. Trading both "
            "sides costs the spread and fee four times.",
        ]
        return "\n".join(lines)

    def _common(self) -> list[str]:
        """Compares the last steps with those before."""
        share, odd = self.days["common"].dropna(), self.days["oddness"].dropna()
        higher = float((share < share.iloc[-1]).mean())
        mix, alone = self.mix
        lines = [
            f"- One common force explains {share.iloc[-1]:.0%} of the movement "
            f"now. It was less on {higher:.0%} of the days before.",
            f"- An equal mix of all moves {mix:.2%} per step. One of them "
            f"alone moves {alone:.2%}.",
        ]
        rank = float((odd < odd.iloc[-1]).mean())
        if rank >= _ODD:
            lines.append(
                "- The last moves fit together badly. They were less unusual "
                f"on {rank:.0%} of the days before."
            )
        return lines

    def _ends(self) -> list[str]:
        """Names the most and the least alike."""
        names, values = list(self.likeness), self.likeness.to_numpy()
        one, two = np.triu_indices(len(names), 1)
        each = values[one, two]
        top, low = int(each.argmax()), int(each.argmin())
        parts = [
            f"{names[one[place]]} and {names[two[place]]} ({each[place]:.2f})"
            for place in (top, low)
        ]
        if top == low:
            return [f"- Correlation of their moves: {parts[0]}."]
        return [f"- Most alike: {parts[0]}. Least alike: {parts[1]}."]

    def _pairs(self) -> list[str]:
        """Describes the pairs that hold."""
        held = self.pairs[self.pairs["holds"]]
        tested, judged = len(self.pairs), int(self.pairs["judged"].sum())
        if held.empty:
            early = f"{judged:,} looked good early and didn't hold later"
            return [
                f"- None. {tested:,} pairs were tested, and "
                + (f"{early}." if judged else "none looked good early.")
            ]
        lines = [_pair(row) for row in held.head(_SHOWN).to_dict("records")]
        if len(held) > _SHOWN:
            lines.append(f"- {len(held) - _SHOWN:,} more are in the tables.")
        return [*lines, f"- {tested:,} pairs were tested."]


def _pair(row: dict) -> str:
    """Describes a pair and its gap today."""
    first, second, ratio = row["first"], row["second"], row["ratio"]
    half, now, usual = row["half_life"], row["now"], row["usual"]
    way = "dear" if now > 0 else "cheap"
    size = abs(np.log1p(now)) / max(usual, 1e-12)
    return (
        f"- {first} and {second}: {first} moves {ratio:.2f}% with each 1% of "
        f"{second}. Half of a gap is gone after {half:,.0f} steps. Now {first} "
        f"is {abs(now):.1%} too {way}, {size:.1f} times the usual gap."
    )


def _common(moves: np.ndarray) -> np.ndarray:
    """Returns the share of the strongest force in each window of steps."""
    found = np.full(len(moves), np.nan)
    for end in range(_WINDOW, len(moves) + 1):
        part = moves[end - _WINDOW : end]
        part = part - part.mean(axis=0)
        size = part.std(axis=0)
        part = part / np.where(size > 0, size, 1)
        found[end - 1] = linalg.svdvals(part)[0] ** 2 / (part**2).sum()
    return found


def _oddness(moves: np.ndarray) -> np.ndarray:
    """Returns how far each step is from those before, all prices at once."""
    found, count = np.full(len(moves), np.nan), moves.shape[1]
    start = max(_WINDOW, 3 * count)
    total = moves[:start].sum(axis=0)
    square = moves[:start].T @ moves[:start]
    for place in range(start, len(moves)):
        mean = total / place
        spread = (square - place * np.outer(mean, mean)) / (place - 1)
        spread += _RIDGE * np.trace(spread) / count * np.eye(count)
        away = moves[place] - mean
        found[place] = away @ linalg.pinvh(spread) @ away / count
        total += moves[place]
        square += np.outer(moves[place], moves[place])
    return found


def _usable(wide: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keeps prices that share most of their steps."""
    notes = []
    days = wide.index.normalize()
    if days.nunique() < len(wide) and days.nunique() >= _FEWEST:
        wide = wide.groupby(days).last()
    enough = wide.notna().mean() >= 1 - _BLANK
    if not enough.all():
        gone = ", ".join(map(str, wide.columns[~enough][:_SHOWN]))
        notes.append(
            f"{int((~enough).sum()):,} prices lack over a fifth of the steps "
            f"and were left out, such as {gone}."
        )
    kept = wide.loc[:, enough]
    if kept.shape[1] > _MOST:
        notes.append(f"Only the first {_MOST} prices were compared.")
    kept = kept.iloc[:, :_MOST].dropna()
    kept = kept.loc[:, kept.nunique() > _FEWEST // 10]
    if kept.shape[1] < 2 or len(kept) < _FEWEST:
        raise ValueError(
            f"Needs two prices that share at least {_FEWEST} steps. "
            + " ".join(notes)
        )
    return kept, notes


def prices_together(data: sources.DataSource) -> PricesTogether:
    """Compares how several prices move, and tests each pair.

    Args:
        data: Table with a date and either one column per price, or a name and
            a price per row.

    Returns:
        How much one force moves them all, how alike they are, the pairs whose
        gap closes, and a report.

    Raises:
        ValueError: If fewer than two prices share 300 steps.
    """
    wide = _price_columns.table(sources.read_data(data))
    prices, notes = _usable(wide)
    prices.columns = [str(name) for name in prices]
    moves = np.diff(np.log(prices.to_numpy()), axis=0)
    size = moves.std(axis=0)
    days = pd.DataFrame(
        {
            "moment": prices.index[1:],
            "common": _common(moves),
            "oddness": _oddness(moves),
        }
    )
    likeness = pd.DataFrame(
        np.corrcoef(moves.T), index=prices.columns, columns=prices.columns
    )
    return PricesTogether(
        days,
        likeness,
        _gaps.find(prices),
        prices,
        (float(moves.mean(axis=1).std()), float(size.mean())),
        tuple(notes),
    )
