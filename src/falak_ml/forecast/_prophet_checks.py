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
        raise ValueError(
            "seasonalities must be a list of dictionaries with name, period "
            "in days and fourier_order. For the usual weekly pattern pass "
            "weekly_seasonality=True."
        )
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
    if settings.get("growth") == "logistic":
        if "cap" not in columns:
            raise ValueError(
                "Logistic growth needs a cap column with the upper limit in "
                'past and future rows. Add it and pass known=("cap",).'
            )
    elif "cap" in columns or "floor" in columns:
        raise ValueError(
            "The columns cap and floor limit logistic growth. Pass "
            'growth="logistic" or rename them.'
        )
