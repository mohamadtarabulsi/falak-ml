# SPDX-License-Identifier: SUL-1.0
"""Find out what a fitted predictor cannot know about a changed input."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _capability_rules as rules
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _predictor_presets as presets

# Past rows with a value as extreme as the asked one, below which a pattern
# rests on next to nothing.
RARE = 5
# Share of an input's movement that another one explains before a model can
# hardly tell their effects apart.
_TOGETHER = 0.8


def blind(recipe) -> bool:
    """Tells whether a recipe is known to never look at inputs."""
    if not _local_recipes.is_local(recipe):
        return False
    name = _local_recipes.encode(recipe)["name"]
    # pylint: disable-next=protected-access
    return name not in rules._LOCAL_KNOWN


def extremes(
    plan: pd.DataFrame, history: pd.DataFrame, columns: list[str]
) -> list[pd.DataFrame]:
    """Builds two plans that move the inputs as far as the history allows."""
    return [
        plan.assign(
            **{name: getattr(history[name], side)() for name in columns}
        )
        for side in ("min", "max")
    ]


def _counts(past: np.ndarray, asked: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Counts past values that are at least as extreme as each asked one."""
    past = np.sort(past[np.isfinite(past)])
    slack = 1e-9 * np.maximum(1, np.abs(asked))
    above = len(past) - np.searchsorted(past, asked - slack, side="left")
    below = np.searchsorted(past, asked + slack, side="right")
    return np.where(up, above, below)


def support(
    plan: pd.DataFrame,
    edited: pd.DataFrame,
    history: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Counts past rows with values like those a scenario asks for.

    Returns:
        One row per changed value, with its position in the plan, and the
        number of past rows at least as extreme in the same series and in all.
    """
    groups = dict(list(history.groupby("unique_id", sort=False)))
    parts = []
    for column in columns:
        asked, planned = edited[column], plan[column]
        moved = plan.index[(asked != planned) & asked.notna()]
        everywhere = history[column].to_numpy(dtype=float)
        for key, rows in plan.loc[moved].groupby("unique_id", sort=False):
            values = asked[rows.index].to_numpy()
            up = values > planned[rows.index].to_numpy()
            own = groups[key][column].to_numpy(dtype=float)
            parts.append(
                pd.DataFrame(
                    {
                        "row": rows.index,
                        "unique_id": key,
                        "column": column,
                        "asked": values,
                        "own": _counts(own, values, up),
                        "all": _counts(everywhere, values, up),
                        "lowest": np.nanmin(own),
                        "highest": np.nanmax(own),
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def _shown(row) -> str:
    """Compares one asked value with the past of its series."""
    past = f"between {row.lowest:g} and {row.highest:g}"
    if row.lowest == row.highest:
        past = f"always {row.lowest:g}"
    return f"{row.unique_id} at {row.asked:g}, so far {past}"


def _named(rows: pd.DataFrame) -> str:
    """Names the first series and counts the others."""
    count = rows["unique_id"].nunique()
    more = f", and {count - 1} more series" if count > 1 else ""
    return _shown(rows.iloc[0]) + more


def unseen(table: pd.DataFrame) -> list[str]:
    """Warns about values that the models never or hardly ever met."""
    lines = []
    for column, rows in table.groupby("column", sort=False):
        never, other = rows[rows["all"] == 0], rows[rows["own"] == 0]
        other = other[other["all"] > 0]
        rare = rows[rows["own"].between(1, RARE - 1)]
        if len(never):
            lines.append(
                f"{column} was never this far out before ({_named(never)}). "
                "No model can know what happens there, so don't rely on the "
                "answer."
            )
        if len(other):
            lines.append(
                f"{column} was this far out only in other series "
                f"({_named(other)}). The answer assumes that all react alike."
            )
        if len(rare):
            lines.append(
                f"{column} was this far out on fewer than {RARE} past dates "
                f"({_named(rare)}). The answer rests on very little."
            )
    return lines


def _centered(history: pd.DataFrame, column: str) -> np.ndarray:
    """Takes the average of each series out of an input."""
    values = history[column].astype(float)
    means = values.groupby(history["unique_id"]).transform("mean")
    return (values - means).fillna(0.0).to_numpy()


def _calendar_share(values: np.ndarray, history, season: int) -> float:
    """Returns the share of an input that its place in the season explains."""
    if season < 2 or not values.any():
        return 0.0
    place = history.groupby("unique_id").cumcount(ascending=False) % season
    fitted = pd.Series(values).groupby(place.to_numpy()).transform("mean")
    return float((fitted**2).sum() / (values**2).sum())


def confounded(
    history: pd.DataFrame, columns: list[str], known, freq: str
) -> list[str]:
    """Warns about inputs whose past moves had a second explanation."""
    lines = []
    for column in columns:
        values = _centered(history, column)
        for other in known:
            if other in columns:
                continue
            twin = _centered(history, other)
            size = np.sqrt((values**2).sum() * (twin**2).sum())
            if size and (values @ twin / size) ** 2 > _TOGETHER:
                lines.append(
                    f"{column} and {other} moved together in the past. The "
                    "models can't tell which of them mattered."
                )
        if _calendar_share(values, history, presets.season(freq)) > _TOGETHER:
            lines.append(
                f"{column} changed on the same days of every season. The "
                "models can't tell its effect from that of the calendar."
            )
    return lines
