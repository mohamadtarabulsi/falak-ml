# SPDX-License-Identifier: SUL-1.0
"""Shortens a leaderboard to what decides between models."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _preferred
from falak_ml.forecast import no_change

_CONFIDENCE = 0.95


def _total_bias(rows: pd.DataFrame) -> pd.Series:
    """Returns the total error of each model as a share of the total."""
    sums = rows.assign(
        gap=rows["prediction"] - rows["actual"], size=rows["actual"].abs()
    )
    sums = sums.groupby("model", observed=True)[["gap", "size"]].sum()
    return sums["gap"] / sums["size"].replace(0, np.nan)


def _status(losses: pd.DataFrame, ends: pd.Series, best: str) -> pd.Series:
    """Tests the loss of each model against the best one, date by date.

    Series share shocks on a date, so each date counts as one observation.
    """
    records = []
    for name in losses.columns.drop(best):
        pairs = pd.DataFrame(
            {
                "origin": losses.index,
                "ds": ends.loc[losses.index].to_numpy(),
                "loss": losses[name].to_numpy(),
                "reference_loss": losses[best].to_numpy(),
            }
        )
        pairs["gap"] = pairs["loss"] - pairs["reference_loss"]
        result = no_change.summarize(pairs, _CONFIDENCE)
        records.append({"model": name, **result})
    table = pd.DataFrame(records).set_index("model")
    no_change.decide(table, _CONFIDENCE)
    status = table["status"].where(
        table["status"].isin(["worse", "too_few"]), "tied"
    )
    return pd.concat([pd.Series({best: "best"}), status])


def shorten(board, rows, objective) -> pd.DataFrame:
    """Keeps the ranking loss and adds the total bias and the ties.

    Args:
        board: Full leaderboard, best model first.
        rows: Forecasts that were scored.
        objective: Loss that ranked them.
    """
    keys = objective.keys
    best = board["model"].iat[0]

    def score(group):
        scores = objective.leaderboard(group).set_index("model")
        return scores[keys[0]]

    status = pd.Series({best: "best"})
    if len(board) > 1:
        losses = _preferred.date_losses(rows, score)
        ends = rows.groupby("origin")["ds"].max()
        status = _status(losses, ends, best)
    return board[["model", *keys]].assign(
        total_bias=board["model"].map(_total_bias(rows)),
        status=board["model"].map(status),
    )
