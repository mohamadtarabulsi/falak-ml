# SPDX-License-Identifier: SUL-1.0
"""Group series that a model of single series can forecast in one call."""

import numpy as np
import pandas as pd


class Rows:
    """Finds the rows of a few series in a frame that is sorted by series."""

    def __init__(self, frame: pd.DataFrame):
        self._frame = frame
        lengths = frame.groupby("unique_id", sort=False).size()
        stops = lengths.cumsum()
        self._spans = {
            name: np.arange(stop - length, stop)
            for name, length, stop in zip(
                lengths.index, lengths, stops, strict=True
            )
        }

    def of(self, names: list[str]) -> pd.DataFrame:
        """Returns the rows of the named series, in the given order."""
        return self._frame.iloc[np.concatenate([self._spans[n] for n in names])]


def groups(frame: pd.DataFrame, requests: pd.DataFrame) -> list[list[str]]:
    """Finds series with the same dates and the same requested origins.

    A series whose values arrive late stays alone, because its delays decide
    how much of the history each forecast can use.

    Args:
        frame: Regular rows with unique_id, ds, origin and available_at.
        requests: Rows with unique_id and origin for each wanted forecast.

    Returns:
        Lists of names that together hold every requested series once.
    """
    rows = frame.groupby("unique_id", sort=False)["ds"].agg(["min", "max"])
    late = frame.loc[frame["available_at"] >= frame["origin"], "unique_id"]
    names = pd.Series(rows.index, index=rows.index)
    rows["alone"] = names.where(names.isin(late), "")
    asked = requests.groupby("unique_id", sort=False)["origin"].agg(tuple)
    rows = rows.join(asked.rename("asked"), how="inner")
    keys = ["min", "max", "alone", "asked"]
    return [list(part.index) for _, part in rows.groupby(keys, sort=False)]
