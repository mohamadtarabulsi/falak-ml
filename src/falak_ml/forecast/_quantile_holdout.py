# SPDX-License-Identifier: SUL-1.0
"""Scores stored probabilistic forecasts against later observed targets."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _preferred
from falak_ml.forecast import _quantile_selection
from falak_ml.forecast.data import read_data
from falak_ml.forecast.panel import _normalize
from falak_ml.forecast.panel import _timestamps

_KEYS = ["unique_id", "ds"]


def _releases(source, dates, freq):
    """Mirrors panel publication defaults even when some leads are omitted."""
    if "available_at" in source:
        times = _timestamps(source["available_at"])
        if (times < dates).any():
            raise ValueError("available_at cannot precede ds")
        return times
    offset = _frequencies.rule(freq)
    tick = pd.Timedelta(1, unit="ns")
    return pd.Series([date + offset - tick for date in dates])


def observed(issued, data, freq, as_of):
    """Aligns outcomes with frozen forecasts for all models."""
    source = read_data(data).reset_index(drop=True)
    labels = _normalize(source, ())
    if labels["y"].isna().any():
        raise ValueError("Holdout requires a complete y for every forecast")
    expected = issued[_KEYS].drop_duplicates()
    if labels.duplicated(_KEYS).any() or len(labels) != len(expected):
        raise ValueError("Expected one outcome per forecast series and date")
    labels["available_at"] = _releases(source, labels["ds"], freq)
    if as_of is not None:
        cutoff = _timestamps(pd.Series([as_of], name="as_of")).iat[0]
        if (labels["available_at"] >= cutoff).any():
            raise ValueError("All holdout labels must be released before as_of")
    forecasts = issued.drop(columns=["actual", "available_at"], errors="ignore")
    result = forecasts.merge(
        labels.rename(columns={"y": "actual"}),
        how="left",
        on=_KEYS,
        validate="m:1",
    )
    if result["actual"].isna().any():
        raise ValueError("Outcomes must match the forecast series and dates")
    return result


def _windows(rows, group, objective):
    """Returns the windows of a group, in which only its own leads count."""
    policy = objective.horizon_weight or (1.0,) * int(rows["horizon"].max())
    leads = set(group["horizon"])
    weights = tuple(
        weight if lead in leads else 0.0
        for lead, weight in enumerate(policy, start=1)
    )
    rows = rows.loc[rows["unique_id"].isin(set(group["unique_id"]))]
    return rows, dataclasses.replace(objective, horizon_weight=weights)


def select(rows, policy, objective, source=None):
    """Pairs distribution scores with the optional ranked median forecasts.

    A running total needs all leads. Pass the complete rows as source when
    rows holds only some of them.
    """
    scores = _quantile_selection.rank_models(
        rows, policy["horizon_weight"], policy["average"]
    )
    if objective is None:
        return scores
    if source is not None and objective.by_row:
        rows, objective = _windows(source, rows, objective)
    medians = rows.loc[rows["quantile"] == 0.5].drop(columns="quantile")
    if medians.empty:
        raise ValueError("Point ranking requires quantile 0.5")
    points = objective.leaderboard(medians)
    return points.merge(
        scores[["model", "pinball", "wql"]], on="model", validate="1:1"
    )


def winner(board, rows, policy, objective):
    """Picks the first model, or the preferred one unless it lost clearly.

    Also returns the reason.
    """
    column = "pinball" if policy["average"] == "micro" else "wql"
    if objective is not None:
        column = objective.keys[0]

    def score(group):
        return select(group, policy, objective).set_index("model")[column]

    return _preferred.winner(board, rows, policy["prefer"], score)


def rank(rows, policy, by, objective=None):
    """Applies selection's weighting and loss within each requested group."""
    labels = _blends_grid.labels(by, "by")
    if set(labels).difference(("unique_id", "horizon")):
        raise ValueError("Group only by unique_id, horizon or both")
    weights = policy["horizon_weight"]
    data = _lead_weights.supported(rows, weights)
    groups = (
        data.groupby(list(labels), sort=False) if labels else [(None, data)]
    )
    scores = []
    for _, group in groups:
        table = select(group, policy, objective, rows)
        for label in reversed(labels):
            table.insert(0, label, group[label].iat[0])
        scores.append(table)
    return pd.concat(scores, ignore_index=True)
