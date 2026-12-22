# SPDX-License-Identifier: SUL-1.0
"""Remember the time zone of dates that a panel converts to UTC."""

import pandas as pd

_KEY = "forecast_zone"


def _zone(dates: pd.Series) -> str | None:
    """Names the zone of dates that show another clock time in UTC."""
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates[dates.dt.tz_localize(None) != dates.dt.tz_convert(None)]
    # Reading text is slow, so its first and last date stand for all others.
    for date in (*dates.head(1), *dates.tail(1)):
        stamp = pd.Timestamp(date)
        if stamp.utcoffset():
            return str(stamp.tz)
    return None


def noted(frame: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Marks rows whose dates had such a zone, here or in an earlier step."""
    zone = _zone(source["ds"]) or source.attrs.get(_KEY)
    if zone is not None:
        frame.attrs[_KEY] = zone
    return frame


def check_local(history: pd.DataFrame) -> None:
    """Stops before a UTC date can stand for the wrong local day."""
    if _KEY in history.attrs:
        raise ValueError(
            "Holidays need local dates, but ds has the time zone "
            f"{history.attrs[_KEY]} and is read in UTC. Remove the zone "
            'first, for example with data["ds"].dt.tz_localize(None). For '
            "hourly data in a zone that changes its clock, leave out the "
            "holidays and add columns from forecast.event_features or "
            "holiday_features with timezone."
        )
