# SPDX-License-Identifier: SUL-1.0
"""Binds reusable trees to their feature order and earliest forecast origin."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation


def _columns(frame, *, target):
    """Extracts feature names in input order and checks release metadata."""
    required = {"unique_id", "ds"}
    if target:
        required.add("y")
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not frame.columns.is_unique
        or not required.issubset(frame)
        or ("y" in frame) != target
        or frame["ds"].dtype.kind != "M"
        or frame["ds"].dt.tz is not None
        or frame["ds"].isna().any()
        or any(not isinstance(key, str) or not key for key in frame)
    ):
        raise ValueError("Expected unique_id, naive ds and y only in history")
    if "forecast_inputs" in frame.attrs:
        raise ValueError("Fitted boosters accept only known covariates")
    return tuple(name for name in frame if name not in required)


def _released(frame, origin):
    """Checks publication before the requested forecast origin."""
    for attr in ("forecast_releases", "forecast_known_at"):
        if attr in frame.attrs:
            values = pd.DatetimeIndex(frame.attrs[attr])
            if len(values) != len(frame) or not (values < origin).all():
                raise ValueError("All input releases must precede the origin")


@dataclasses.dataclass(frozen=True)
class Schema:
    """Holds the schema required by one fitted booster."""

    known: tuple[str, ...]
    origin: pd.Timestamp
    freq: str
    horizon: int
    bridge: int

    def __post_init__(self):
        _validation.positive(self.horizon, "horizon")
        if self.horizon > 1024:
            raise ValueError("Expected horizon <= 1024")
        if (
            not isinstance(self.bridge, int)
            or isinstance(self.bridge, bool)
            or not 0 <= self.bridge < self.horizon
        ):
            raise ValueError("Expected integer 0 <= bridge < horizon")
        if (
            not isinstance(self.freq, str)
            or not self.freq.strip()
            or len(self.freq) > 64
            or _frequencies.rule(self.freq).n <= 0
            or not isinstance(self.origin, pd.Timestamp)
            or pd.isna(self.origin)
            or self.origin.tz is not None
        ):
            raise ValueError("Expected a positive frequency and finite origin")
        if (
            any(not isinstance(key, str) or not key for key in self.known)
            or set(self.known).intersection({"unique_id", "ds", "y"})
            or len(set(self.known)) != len(self.known)
        ):
            raise ValueError("Expected distinct covariate names")

    def _dates(self, last):
        return pd.date_range(
            last, periods=self.horizon + 1, freq=_frequencies.rule(self.freq)
        )[1:]

    @classmethod
    def training(cls, history, freq, horizon, bridge):
        """Gets the training cutoff without asking for any inference data."""
        known = _columns(history, target=True)
        last = history["ds"].max()
        schema = cls(known, last, freq, horizon, bridge)
        dates = schema._dates(last)
        origin = dates[bridge]
        _released(history, origin)
        # Only the grid and column order matter when creating training rows.
        frame = pd.MultiIndex.from_product(
            (history["unique_id"].unique(), dates), names=["unique_id", "ds"]
        ).to_frame(index=False)
        values = pd.DataFrame(0.0, index=frame.index, columns=known)
        future = pd.concat((frame, values), axis=1)
        future.attrs["forecast_origin"] = origin
        return dataclasses.replace(schema, origin=origin), future

    def align(self, history, future):
        """Orders features identically to training and bars earlier cutoffs."""
        if set(_columns(history, target=True)) != set(self.known) or set(
            _columns(future, target=False)
        ) != set(self.known):
            raise ValueError("Expected the fitted covariates")
        dates = self._dates(history["ds"].max())
        origin = dates[self.bridge]
        if origin < self.origin:
            raise ValueError("Prediction origin precedes training cutoff")
        if (
            future["ds"].nunique() != self.horizon
            or future.attrs.get("forecast_origin", origin) != origin
        ):
            raise ValueError("Expected fitted horizon and publication bridge")
        _released(history, origin)
        _released(future, origin)
        aligned = future[["unique_id", "ds", *self.known]].copy()
        aligned.attrs["forecast_origin"] = origin
        return aligned
