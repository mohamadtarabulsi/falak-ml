# SPDX-License-Identifier: SUL-1.0
"""Checks the outer publication cutoff when calling a model directly."""

import datetime

import numpy as np
import pandas as pd

from falak_ml.forecast.panel import _timestamps


def _stamps(frame: pd.DataFrame, name: str) -> pd.DatetimeIndex | None:
    """Parses one release time per row in the caller's original order."""
    if name not in frame.attrs:
        return None
    stamps = pd.Series(frame.attrs[name], name=name)
    if len(stamps) != len(frame):
        raise ValueError(
            f"Missing or misaligned {name}, expected one timestamp per row"
        )
    result = pd.DatetimeIndex(_timestamps(stamps))
    zone = frame["ds"].dt.tz
    if zone is not None:
        return result.tz_localize("UTC").tz_convert(zone)
    return result


def checked(
    history: pd.DataFrame, future: pd.DataFrame, *, use_known: bool
) -> tuple[pd.DatetimeIndex | None, pd.DatetimeIndex | None]:
    """Checks actual availability before filtering simulated origins."""
    if not history.attrs and not future.attrs:
        return None, None
    origin = future.attrs.get("forecast_origin", future["ds"].min())
    if (
        not isinstance(origin, (datetime.datetime, np.datetime64))
        or not (future["ds"] == origin).any()
    ):
        raise ValueError("forecast_origin must belong to the future grid")

    releases = _stamps(history, "forecast_releases")
    if releases is not None and (
        (releases < pd.DatetimeIndex(history["ds"])).any()
        or (releases >= origin).any()
    ):
        raise ValueError(
            "History targets require a complete history with "
            "ds <= forecast_releases < forecast origin"
        )
    if not use_known:
        return releases, None
    known_at = _stamps(history, "forecast_known_at")
    for stamps in (known_at, _stamps(future, "forecast_known_at")):
        if stamps is not None and (stamps >= origin).any():
            raise ValueError(
                "forecast_known_at must be strictly before the forecast origin"
            )
    return releases, known_at
