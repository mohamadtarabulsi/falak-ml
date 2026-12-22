# SPDX-License-Identifier: SUL-1.0
"""Keeps a trusted candidate unless past forecasts clearly favor another."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _choice
from falak_ml.forecast import _objective as objectives
from falak_ml.forecast import _predictor_stages as layers
from falak_ml.forecast import _pretrained_presets as pretrained


def settle(name, choices, preset, stages=None, weights=None) -> str | None:
    """Checks the requested candidate or takes the one named by a preset."""
    if weights is not None:
        if stages or name is not None:
            raise ValueError("weights replace prefer and staged windows")
        _choice.fixed(weights, choices)
        return None
    if name is None:
        led = pretrained.leads(preset) and pretrained.NAME in choices
        return pretrained.NAME if led and not stages else None
    if stages:
        raise ValueError("prefer does not apply to staged windows")
    if name not in choices:
        raise ValueError(f"Unknown candidate in prefer: {name!r}")
    return name


def retained(policy, models) -> dict:
    """Forgets a preference for a model that failed or was dropped."""
    kept = policy["prefer"] if policy["prefer"] in models else None
    return dict(policy, prefer=kept)


def date_losses(rows, score) -> pd.DataFrame:
    """Scores every model separately at each date."""
    table = {}
    for origin, group in rows.groupby("origin"):
        try:
            table[origin] = score(group)
        except ValueError:
            # A relative loss is undefined when every outcome is zero.
            continue
    return pd.DataFrame(table).T.dropna()


def _held_out(rows, favorite, fit, score) -> pd.DataFrame:
    """Scores the blend on each date after fitting it on the others.

    A blend always looks good on the dates that shaped it.
    """
    frames = []
    for origin, group in rows.groupby("origin"):
        members = layers.frames(group)
        blend = fit.combine(members, fit.votes(rows[rows["origin"] != origin]))
        frames.extend((members[favorite], blend))
    return date_losses(pd.concat(frames), score)[[favorite, "ensemble"]]


@dataclasses.dataclass(frozen=True)
class Blending:
    """How to choose votes, apply them and score the result."""

    select: abc.Callable
    combine: abc.Callable
    objective: objectives.PredictorObjective
    size: int

    def votes(self, rows) -> dict[str, int]:
        """Fits greedy votes to all of these rows."""
        return self.select(rows, self.size, self.objective, None)[1]

    def score(self, rows) -> pd.Series:
        """Returns the loss of each model."""
        board = self.objective.leaderboard(rows)
        return board.set_index("model")[self.objective.keys[0]]


def votes(rows, counts, favorite, fit) -> tuple[dict, _choice.Choice]:
    """Replaces the fitted blend with the favorite unless the blend wins.

    Returns:
        The votes to deploy and the reason for them.
    """
    held = favorite is not None and favorite in set(rows["model"])
    dates = rows["origin"].nunique()
    if not held or set(counts) == {favorite}:
        return counts, _choice.lowest(counts, dates, favorite if held else None)
    if dates < _choice.MINIMUM:
        return {favorite: 1}, _choice.scarce(favorite, dates)
    losses = _held_out(rows, favorite, fit, fit.score)
    wins, choice = _choice.duel(losses, _choice.describe(counts))
    return counts if wins else {favorite: 1}, choice


def settled(rows, counts, favorite, weights, fit):
    """Uses the weights set by the user, or else the ones that hold up."""
    if weights is not None:
        return _choice.fixed(weights, set(rows["model"]))
    return votes(rows, counts, favorite, fit)


def _best_elsewhere(losses, favorite) -> pd.DataFrame:
    """Scores the winner of the other dates on each date."""
    totals = losses.sum()
    rival = [
        row[(totals - row).drop(favorite).idxmin()]
        for _, row in losses.iterrows()
    ]
    return losses[[favorite]].assign(rival=rival)


def winner(board, rows, favorite, score) -> tuple[str, _choice.Choice]:
    """Returns the best quantile model, or the favorite if it holds up."""
    leader = board["model"].iat[0]
    held = favorite in set(board["model"])
    dates = rows["origin"].nunique()
    if not held or favorite == leader:
        kept = favorite if held else None
        return leader, _choice.lowest({leader: 1}, dates, kept)
    if dates < _choice.MINIMUM:
        return favorite, _choice.scarce(favorite, dates)
    losses = _best_elsewhere(date_losses(rows, score), favorite)
    wins, choice = _choice.duel(losses, leader)
    return leader if wins else favorite, choice
