# SPDX-License-Identifier: SUL-1.0
"""Check the seasons, gates and growth limits of a Prophet recipe."""

from collections import abc
import copy

import numpy as np

from falak_ml.forecast._regression_features import Panel


def copied_seasons(
    seasonalities: abc.Sequence[abc.Mapping],
) -> tuple[abc.Mapping, ...]:
    """Copies the user's seasons after checking their required fields."""
    if (
        not isinstance(seasonalities, abc.Sequence)
        or isinstance(seasonalities, str)
        or any(
            not isinstance(item, abc.Mapping)
            or not {"name", "period", "fourier_order"}.issubset(item)
            for item in seasonalities
        )
    ):
        raise ValueError("Expected named seasonalities.")
    return copy.deepcopy(tuple(seasonalities))


def gates(
    panel: Panel,
    columns: list[str],
    seasons: abc.Sequence[abc.Mapping],
    terms: abc.Mapping,
) -> set[str]:
    """Finds the columns that switch seasons on and checks their values."""
    conditions = {
        season["condition_name"]
        for season in seasons
        if season.get("condition_name") is not None
    }
    if missing := (conditions | terms.keys()).difference(columns):
        raise ValueError(f"Missing known Prophet columns {sorted(missing)}.")
    for name in conditions:
        if not np.isin(panel.known[:, :, columns.index(name)], (0, 1)).all():
            raise ValueError(f"Expected binary condition column {name!r}.")
    return conditions


def check_growth(settings: abc.Mapping, columns: list[str]) -> None:
    """Asks for a cap with logistic growth and for no limits without it."""
    logistic = settings.get("growth") == "logistic"
    if logistic != ("cap" in columns) or ("floor" in columns and not logistic):
        raise ValueError("Use cap and optional floor for logistic growth.")
