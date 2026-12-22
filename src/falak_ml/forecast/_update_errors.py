# SPDX-License-Identifier: SUL-1.0
"""Explain why new rows do not continue a fitted model."""

import types
from collections import abc

import pandas as pd

_MODEL = types.MappingProxyType(
    {
        "unknown": "Forecast new series with transfer",
        "early": (
            "Send only later rows. If earlier values were corrected, pass "
            "the whole histories to replace_history"
        ),
        "missing": (
            "forecast.incremental_regression updates each series on its own "
            "dates"
        ),
    }
)
PREDICTOR = types.MappingProxyType(
    {
        "unknown": (
            "Pass its whole history to predict_panel for a forecast, or call "
            "fit to train on it"
        ),
        "early": (
            "Send only later rows. If earlier values were corrected, pass "
            "the whole histories to predict_panel for a forecast, or call fit"
        ),
        "missing": (
            "predict_panel can forecast the others while you wait. "
            "Predictor(max_gap=...) fills late rows, and "
            "Predictor(keep_ended=True) drops series that stopped"
        ),
    }
)


def _first(names: pd.Index) -> str:
    """Names one series and counts the rest."""
    others = f" and {len(names) - 1} more" if len(names) > 1 else ""
    return f"{names[0]}{others}"


def mismatch(
    rows: pd.DataFrame,
    ids: abc.Iterable,
    origin: pd.Timestamp,
    advice: abc.Mapping[str, str] = _MODEL,
) -> ValueError:
    """Names the first series that does not go on at origin.

    Args:
        rows: Checked new rows.
        ids: Series the model can update.
        origin: The date that follows the stored history.
        advice: What to do about unknown or missing series and early rows.
    """
    ids = pd.Index(list(ids))
    starts = rows.groupby("unique_id")["ds"].min()
    unknown = starts.index.difference(ids, sort=False)
    if len(unknown):
        found, hint = f"Unknown series: {_first(unknown)}", advice["unknown"]
    elif starts.min() < origin:
        found = f"The rows of {starts.idxmin()} start at {starts.min()}"
        hint = advice["early"]
    elif starts.max() > origin:
        found = f"The rows of {starts.idxmax()} start at {starts.max()}"
        hint = "Add the rows in between"
    else:
        missing = ids.difference(starts.index, sort=False)
        found, hint = f"No rows for {_first(missing)}", advice["missing"]
    return ValueError(
        f"Updates must start at {origin} with consecutive dates for every "
        f"fitted ID. {found}. {hint}"
    )


def check(
    rows: pd.DataFrame,
    history: pd.DataFrame,
    ended: pd.DataFrame | None,
    origin: pd.Timestamp,
) -> None:
    """Stops the update of a predictor before any of its models runs."""
    starts = rows.groupby("unique_id")["ds"].min()
    ids = history["unique_id"].unique()
    if ended is not None:
        gone = starts.index.intersection(ended["unique_id"].unique())
        if len(gone):
            raise ValueError(
                f"Updates cannot bring back {_first(gone)}, which ended "
                "before. Call fit on all rows to forecast it again"
            )
    if set(starts.index) != set(ids) or starts.ne(origin).any():
        raise mismatch(rows, ids, origin, PREDICTOR)
