# SPDX-License-Identifier: SUL-1.0
"""Fit future calendar features separately on each series' published history."""

from __future__ import annotations
import os

from collections import abc
import dataclasses
from types import MappingProxyType

import numpy as np
import pandas as pd

from falak_ml.forecast import _series_encoder_archive
from falak_ml.forecast import _shared
from falak_ml.forecast import objects
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.encoders import (
    FittedEncoder,
    SequentialEncoder,
    _source,
)
from falak_ml.forecast.panel import Panel, _series_ids, _timestamps


def _groups(frame: pd.DataFrame) -> abc.Mapping[str, np.ndarray]:
    """Return positional indices, even with duplicate input index labels."""
    if frame.empty or not frame.columns.is_unique or "unique_id" not in frame:
        raise ValueError("Expected nonempty rows with unique_id")
    ids = _series_ids(frame)
    return frame.groupby(ids.to_numpy(), sort=False).indices


def _restore(frame: pd.DataFrame, name: str, attribute: str) -> None:
    """Make row-aligned publication times explicit before splitting by ID."""
    if attribute not in frame.attrs:
        return
    stamps = _timestamps(pd.Series(frame.attrs[attribute]))
    if len(stamps) != len(frame):
        raise ValueError(f"Expected one {attribute} value per row")
    if name in frame:
        existing = _timestamps(frame[name])
        stamps = np.maximum(existing.to_numpy(), stamps.to_numpy())
    frame[name] = np.asarray(stamps)


def _schema(member: FittedEncoder) -> tuple:
    """Only the anchor, publication cutoff and scaling may differ by ID."""
    plan = member._plan  # pylint: disable=protected-access
    return (
        member.columns,
        plan.freq,
        plan.timezone,
        plan.cyclic,
        plan.calendar,
        plan.position,
        plan.functions,
    )


@dataclasses.dataclass(frozen=True)
class SeriesEncoder(abc.Mapping[str, FittedEncoder]):
    """One immutable fitted calendar encoder per normalized series ID.

    Use fit_series_encoder to fit from history. Index this collection by
    string ID to inspect an individual encoder's center, scale and known_at.
    """

    _members: abc.Mapping[str, FittedEncoder] = dataclasses.field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self._members, abc.Mapping) or not self._members:
            raise ValueError("Expected at least one series encoder")
        members = dict(self._members)
        if not all(
            isinstance(key, str) and isinstance(value, FittedEncoder)
            for key, value in members.items()
        ):
            raise ValueError("Expected string IDs mapped to fitted encoders")
        _series_ids(pd.DataFrame({"unique_id": list(members)}))
        schema = _schema(next(iter(members.values())))
        if any(_schema(member) != schema for member in members.values()):
            raise ValueError("Expected a common encoding plan across IDs")
        object.__setattr__(self, "_members", MappingProxyType(members))

    def __iter__(self) -> abc.Iterator[str]:
        return iter(self._members)

    def __len__(self) -> int:
        return len(self._members)

    def __getitem__(self, key: str) -> FittedEncoder:
        return self._members[key]

    @property
    def columns(self) -> tuple[str, ...]:
        """Shared generated names in feature order."""
        return next(iter(self.values())).columns

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Write built-in feature definitions and per-ID numeric state."""
        with objects.fallback(self, path, data_only):
            _series_encoder_archive.save(path, self)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> SeriesEncoder:
        """Restore an archive without executing user functions."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return cls(_series_encoder_archive.load(path))

    def transform(
        self, data: DataSource | Panel, *, past: bool = False
    ) -> pd.DataFrame:
        """Use the fitted ID-specific features, preserving input row order.

        Pass past=True only for features used as observed channels. Otherwise
        each row's known_at is bounded below by its series' fit cutoff and
        any existing covariate publication time.
        """
        frame = _source(data).copy()
        groups = _groups(frame)
        unknown = set(groups).difference(self)
        if unknown:
            raise ValueError(f"Unseen series IDs: {sorted(unknown)}")
        if not past:
            _restore(frame, "known_at", "forecast_known_at")
        metadata = frame.attrs
        frame.attrs = {}
        chunks = []
        for key, indices in groups.items():
            part = self[key].transform(frame.iloc[indices], past=past)
            part.index = indices
            chunks.append(part)
        result = pd.concat(chunks).sort_index()
        result.index = frame.index
        result.attrs = metadata
        if not past and "forecast_known_at" in metadata:
            result.attrs["forecast_known_at"] = _shared.Shared(
                result["known_at"]
            )
        return result

    def future(self, data: DataSource) -> pd.DataFrame:
        """Append features to a future grid for any subset of trained IDs."""
        frame = _source(data)
        if "y" in frame and frame["y"].notna().any():
            raise ValueError("Future inputs must not contain observed y")
        return self.transform(frame.drop(columns="y", errors="ignore"))


def fit_series_encoder(
    history: DataSource | Panel,
    encoder: SequentialEncoder,
    *,
    freq: str | None = None,
    origin: pd.Timestamp | None = None,
    validation_windows: int = 0,
    block_size: int = 1,
) -> SeriesEncoder:
    """Fit each series with its own position origin and scaling statistics.

    Args:
        history: Observations with unique_id, ds, y and optional available_at.
        encoder: Common feature definitions and scaling choice.
        freq: Shared calendar, defaulting to the panel frequency or daily.
        origin: Exclusive publication cutoff across all IDs. Omit to use the
            next date after each individual series ends.
        validation_windows: Hold back this many final blocks per series.
        block_size: Number of dates per held-out block.

    Returns:
        A frozen mapping from string IDs to fitted encoders.
    """
    if not isinstance(encoder, SequentialEncoder):
        raise ValueError("Expected a SequentialEncoder")
    if freq is None and isinstance(history, Panel):
        freq = history.freq
    frame = _source(history).copy()
    groups = _groups(frame)
    _restore(frame, "available_at", "forecast_releases")
    frame.attrs = {}
    return SeriesEncoder(
        {
            key: encoder.fit(
                frame.iloc[indices],
                freq=freq,
                origin=origin,
                validation_windows=validation_windows,
                block_size=block_size,
            )
            for key, indices in groups.items()
        }
    )
