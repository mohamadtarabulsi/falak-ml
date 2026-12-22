# SPDX-License-Identifier: SUL-1.0
"""Selects the rows of a panel that a neural model can train on or read."""

import pandas as pd


def released(frame: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Keeps the dates before the first target that comes out too late."""
    late = frame.loc[frame["available_at"] >= origin, "ds"]
    if not late.empty:
        frame = frame[frame["ds"] < late.min()]
    if frame.empty:
        raise ValueError(
            "No common published history before origin. The first date has a "
            f"target with available_at on {origin} or later. Check that column"
        )
    return frame
