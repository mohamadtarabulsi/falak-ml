# SPDX-License-Identifier: SUL-1.0
"""Compares stated chances with how often the thing happened."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text as text
from falak_ml.forecast import data as sources
from falak_ml.tables import _spellings

_FEWEST = 30
_BANDS = 10
_FEWEST_BAND = 15
# Two tests together raise a false alarm in 5% of honest lists.
_LIMIT = 2.24
_SURE = (
    "probability probabilities prob chance chances odds implied likelihood yes"
).split()
_WORDS = [
    *_SURE,
    *"confidence score price forecast predicted prediction pd p".split(),
]
_HAPPENED = (
    "outcome result happened won win settled settlement resolved occurred "
    "actual event defaulted default label target y"
).split()
_YES = _spellings.YES | {"won", "win", "happened", "hit"}
_NO = _spellings.NO | {"lost", "loss", "missed", "miss"}


@dataclasses.dataclass(frozen=True, eq=False)
class ChanceCheck:
    """How honest a list of chances is.

    Attributes:
        table: One row per band of chances with the mean chance, the share
            that happened, its 90% range and the number of rows.
        brier: Mean squared distance between chance and outcome.
        usual: The same if every row had been given the overall share.
        gap: Mean chance minus the share that happened.
        shift: The gap in standard errors.
        spread: How much too close to 0% and 100% the chances are, or to 50%
            if negative, in standard errors (Spiegelhalter 1986).
        count: Number of rows.
        notes: How the table was read.
    """

    table: pd.DataFrame
    brier: float
    usual: float
    gap: float
    shift: float
    spread: float
    count: int
    notes: list[str]

    @property
    def honest(self) -> bool:
        """Says whether chance alone explains the differences."""
        return max(abs(self.shift), abs(self.spread)) < _LIMIT

    def report(self) -> str:
        """Explains the result in plain words."""
        better = 1 - self.brier / self.usual if self.usual else 0.0
        verdict = "No sign that the chances are off."
        if not self.honest:
            verdict = f"The chances are off. {self._pattern()}"
        useful = "They tell the rows apart"
        if better <= 0:
            useful = "They are no better than one chance for all"
        lines = [
            verdict,
            f"- {useful}: Brier score {self.brier:.3f} against "
            f"{self.usual:.3f} if every row got the same chance.",
        ]
        for row in self.table.itertuples():
            lines.append(
                f"- Said {row.stated:.0%}, happened {row.happened:.0%} of "
                f"{row.rows:,} times (range {row.low:.0%} to {row.high:.0%})."
            )
        lines += [f"- {note}" for note in self.notes]
        lines.append(
            "- Rows about the same event count as one. Keep one of them, or "
            "this looks surer than it is."
        )
        return "\n".join(lines)

    def _pattern(self) -> str:
        """Says in which way the chances are off."""
        if abs(self.shift) >= _LIMIT:
            way = "high" if self.gap > 0 else "low"
            return f"They are {abs(self.gap):.0%} too {way} on average."
        if self.spread > 0:
            return "They are too close to 0% and 100%."
        return "They are too close to 50%."


def _shares(values: pd.Series) -> pd.Series | None:
    """Reads chances as shares, also when written as percent or cents."""
    try:
        numbers = pd.to_numeric(text.numbers(values)[0])
    except ValueError:
        return None
    known = numbers.dropna()
    if known.empty or known.min() < 0 or known.nunique() < 3:
        return None
    if known.max() <= 1:
        return numbers
    return numbers / 100 if known.max() <= 100 else None


def _answers(values: pd.Series) -> pd.Series | None:
    """Reads yes and no, won and lost, or 1 and 0."""
    words = values.astype(str).str.strip().str.lower()
    words = words.where(~text.is_blank(values))
    kinds = {*words.dropna().unique()}
    if len(kinds) != 2 or not kinds <= _YES | _NO or kinds <= _NO:
        return None
    return words.map(lambda word: word in _YES, na_action="ignore").astype(
        float
    )


def _rank(name: object, known: list[str]) -> int:
    places = [
        known.index(word)
        for word in _column_roles.words(str(name))
        if word in known
    ]
    return min(places, default=len(known))


def find(frame: pd.DataFrame) -> tuple[str | None, str | None]:
    """Finds the column with the chances and the one with what happened.

    Returns:
        Both names, with None for a column that isn't there.
    """
    happened = [
        name
        for name in frame
        if _rank(name, _HAPPENED) < len(_HAPPENED)
        and _answers(frame[name]) is not None
    ]
    stated = [
        name
        for name in frame
        if name not in happened
        and _rank(name, _WORDS) < len(_WORDS)
        and _shares(frame[name]) is not None
    ]
    return (
        min(stated, key=lambda name: _rank(name, _WORDS), default=None),
        min(happened, key=lambda name: _rank(name, _HAPPENED), default=None),
    )


def recognized(frame: pd.DataFrame) -> tuple[str, str] | None:
    """Finds the two columns if a name leaves no doubt about the chances."""
    chance, outcome = find(frame)
    if outcome is None or _rank(chance, _WORDS) >= len(_SURE):
        return None
    return chance, outcome


def _bands(stated: np.ndarray, happened: np.ndarray) -> pd.DataFrame:
    """Counts what happened in bands of equal size."""
    count = max(1, min(_BANDS, len(stated) // _FEWEST_BAND))
    order = np.argsort(stated, kind="stable")
    rows = []
    for chosen in np.array_split(order, count):
        hits = int(happened[chosen].sum())
        # Clopper and Pearson (1934).
        ends = stats.binomtest(hits, len(chosen)).proportion_ci(0.9)
        rows.append(
            {
                "stated": stated[chosen].mean(),
                "happened": hits / len(chosen),
                "low": ends.low,
                "high": ends.high,
                "rows": len(chosen),
            }
        )
    return pd.DataFrame(rows)


def _errors(differences: np.ndarray, variances: np.ndarray) -> float:
    """Returns a sum in standard errors."""
    total = variances.sum()
    return float(differences.sum() / np.sqrt(total)) if total else 0.0


def check_chances(
    data: sources.DataSource,
    *,
    chance: str | None = None,
    outcome: str | None = None,
) -> ChanceCheck:
    """Checks whether 70% really means seven times in ten.

    It takes prices of event contracts, scores of a model or the forecasts
    of a person, with what happened beside each one.

    Args:
        data: Table or file with one row per event.
        chance: Column with the stated chances, as shares, percent or cents.
            Found by name if omitted.
        outcome: Column that says whether it happened. Found if omitted.

    Returns:
        The stated chances beside the real shares, and a report.

    Raises:
        ValueError: If a column is missing, or there are too few rows.
    """
    frame = sources.read_data(data)
    found = find(frame)
    chance, outcome = chance or found[0], outcome or found[1]
    if chance not in frame or outcome not in frame:
        raise ValueError(
            "Can't tell which column holds the chances and which one says "
            f"what happened. Pass chance= and outcome= from {list(frame)}"
        )
    stated, happened = _shares(frame[chance]), _answers(frame[outcome])
    if stated is None or happened is None:
        raise ValueError(
            f"{chance} needs chances from 0 to 1 or 0 to 100, and {outcome} "
            "needs yes and no or 1 and 0"
        )
    known = stated.notna() & happened.notna()
    if known.sum() < _FEWEST:
        raise ValueError(f"Bring at least {_FEWEST} rows with an outcome")
    said = stated[known].to_numpy(dtype=float)
    real = happened[known].to_numpy(dtype=float)
    share, brier = real.mean(), np.mean((said - real) ** 2)
    # Honest chances leave each outcome with this much room.
    room, tilt = said * (1 - said), 1 - 2 * said
    return ChanceCheck(
        table=_bands(said, real),
        brier=float(brier),
        usual=float(share * (1 - share)),
        gap=float(said.mean() - share),
        shift=_errors(said - real, room),
        spread=_errors((real - said) * tilt, room * tilt**2),
        count=len(said),
        notes=[f"Chances: {chance}. What happened: {outcome}."],
    )
