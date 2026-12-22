# SPDX-License-Identifier: SUL-1.0
"""Say in words what happened between two forecasts."""

import pandas as pd

from falak_ml.forecast import _change_worlds as worlds
from falak_ml.forecast import _plain_words as plain

TITLES = {
    worlds.DATA: "newer data arrived",
    worlds.CORRECTIONS: "past data was corrected",
    worlds.PLAN: "planned inputs were edited",
    worlds.MODELS: "the models or settings changed",
}
_PAST = "past row"


def moved(row: pd.Series) -> str:
    """Describes a change of a total."""
    old, new, change = row["old"], row["new"], row["change"]
    if not change:
        return f"unchanged at {plain.number(new)}"
    side = "up" if change > 0 else "down"
    return (
        f"{side} {plain.number(abs(change))}, from {plain.number(old)} to "
        f"{plain.number(new)}"
    )


def _rows(count: int, noun: str) -> str:
    ending = "" if count == 1 else "s"
    return f"{count:,} {noun}{ending}"


def _arrived(pair: worlds.Worlds, key: str, change: float) -> str:
    """Compares the new rows of a series with what had been expected."""
    news = pair.new.history.loc[key]
    news = news.loc[news.index >= pair.old.origin, "y"]
    count = _rows(len(news), "new date")
    expected = pair.old.forecast.loc[key].reindex(news.index)
    seen = news[expected.notna()].sum()
    guess = expected.sum()
    share = (seen - guess) / abs(guess) if guess else 0.0
    if abs(share) < 0.01 or (seen > guess) != (change > 0):
        # The surprise doesn't explain the direction, so don't suggest it.
        return f"{count} changed what the models go by"
    side = "above" if seen > guess else "below"
    return f"{count} came in {plain.percent(share)} {side} the old forecast"


def _fixed(pair: worlds.Worlds, key: str) -> str:
    """Counts the corrections in the past of a series."""
    marks = pair.corrected
    own = marks[marks.index.get_level_values(0) == key]
    count = int(own.any(axis=1).sum())
    texts = []
    if count:
        old = pair.old.history.loc[own.index, "y"].sum()
        new = pair.new.history.loc[own.index, "y"].sum()
        texts.append(
            f"{_rows(count, _PAST)} corrected, by "
            f"{plain.signed(new - old)} in total"
        )
    moves = pair.moved_rows
    extra = int((moves.get_level_values(0) == key).sum())
    if extra:
        texts.append(f"{_rows(extra, _PAST)} added or removed")
    return " and ".join(texts) or "past data of other series changed"


def _edited(pair: worlds.Worlds, key: str) -> str:
    """Names the inputs of a series that are not as planned before."""
    marks = pair.replanned
    own = marks[marks.index.get_level_values(0) == key]
    counts = own.sum().astype(int)
    texts = [
        f"{name} edited on " + _rows(count, "date")
        for name, count in counts.items()
        if count
    ]
    return " and ".join(texts) or "inputs of other series were edited"


def _mix(side: worlds.Side) -> str:
    """Lists the deployed models with their shares."""
    counts = side.fit.counts
    total = sum(counts.values())
    parts = sorted(counts.items(), key=lambda pair: -pair[1])
    return plain.listed([f"{name} {n / total:.0%}" for name, n in parts])


def _remodeled(pair: worlds.Worlds) -> str:
    """Compares the mix of models before and after."""
    old, new = _mix(pair.old), _mix(pair.new)
    if old != new:
        return f"the mix is now {new} instead of {old}"
    if pair.old.setup != pair.new.setup:
        return "the same models use other settings"
    return "training the same models again gave another result"


def _what(pair: worlds.Worlds, key: str, reason: str, change: float) -> str:
    """Says what happened to a series for one reason."""
    if reason == worlds.DATA:
        return _arrived(pair, key, change)
    if reason == worlds.CORRECTIONS:
        return _fixed(pair, key)
    if reason == worlds.PLAN:
        return _edited(pair, key)
    return _remodeled(pair)


def reasons(pair: worlds.Worlds, table: pd.DataFrame) -> pd.DataFrame:
    """Sums the reasons per series and says what happened."""
    sums = table.groupby(level=0)[list(worlds.REASONS)].sum()
    found = [
        (key, name, change, _what(pair, key, name, change))
        for key, row in sums.iterrows()
        for name, change in row[row != 0].items()
    ]
    result = pd.DataFrame(
        found, columns=["unique_id", "reason", "change", "what"]
    )
    order = result["change"].abs().sort_values(ascending=False).index
    result = result.loc[order]
    return result.sort_values("unique_id", kind="stable", ignore_index=True)
