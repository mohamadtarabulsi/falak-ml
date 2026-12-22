# SPDX-License-Identifier: SUL-1.0
"""Learns numeric scales and one-hot columns for fixed series attributes."""

from collections import abc
import dataclasses
import os

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _ragged, _remote, _static_archive
from falak_ml.forecast._ragged import _labels
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import (
    _numbers,
    _RESERVED,
    _series_ids,
    _timestamps,
)


def _attributes(
    frame: pd.DataFrame, numeric: tuple[str, ...], categorical: tuple[str, ...]
) -> tuple[pd.Series, pd.DataFrame]:
    """Checks the panel and extracts one canonical record per ID."""
    if frame.empty or "ds" not in frame:
        raise ValueError("Expected nonempty rows with ds")
    frame = frame.reset_index(drop=True)
    dates = _timestamps(frame["ds"])
    rows = pd.DataFrame({"ds": dates, "unique_id": _series_ids(frame)})
    if rows.duplicated().any():
        raise _calendar_errors.repeated(rows)
    for key in numeric:
        if key not in frame:
            raise ValueError(f"Missing numeric column {key}")
        rows[key] = _numbers(frame[key])
    for key in categorical:
        rows[key] = _labels(frame, key)
    if "static_at" in frame:
        releases = _timestamps(frame["static_at"])
        if (releases >= dates).any():
            raise ValueError("static_at must be strictly before the first ds")
        rows["static_at"] = releases
    ids = rows.pop("unique_id")
    del rows["ds"]
    if (rows.groupby(ids).nunique() != 1).to_numpy().any():
        raise ValueError("Static values must be constant within each ID")
    table = rows.set_index(ids)
    return ids, table[~table.index.duplicated()].sort_index()


def _scales(
    table: pd.DataFrame, numeric: tuple[str, ...], scale: bool
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Computes population moments, giving equal weight to each series."""
    if not scale:
        return (0.0,) * len(numeric), (1.0,) * len(numeric)
    values = table[list(numeric)].to_numpy(dtype=float)
    # Normalize first to avoid overflow when squaring large values.
    extent = np.abs(values).max(axis=0)
    ratios = values / np.where(extent == 0, 1, extent)
    means = ratios.mean(axis=0) * extent
    spreads = ratios.std(axis=0) * extent
    return tuple(means), tuple(np.where(spreads == 0, 1, spreads))


@dataclasses.dataclass(frozen=True, eq=False)
class StaticEncoder:
    """Reusable transformation fitted by fit_static_encoder.

    Attributes:
        numeric: Source columns for continuous features.
        unknown: Policy for labels outside the learned vocabulary.
        feature_names: Generated numeric columns in output order.
    """

    numeric: tuple[str, ...]
    unknown: str
    feature_names: tuple[str, ...]
    _levels: _ragged.Vocabulary
    _means: tuple[float, ...]
    _spreads: tuple[float, ...]
    _training: pd.DataFrame = dataclasses.field(repr=False)
    _scale: bool = dataclasses.field(default=True, repr=False)

    @property
    def categories(self) -> dict[str, tuple[str | int, ...]]:
        """Returns each field's labels in one-hot column order."""
        return dict(self._levels)

    def _check_training_ids(self, table: pd.DataFrame) -> None:
        """Rejects changed attributes and dropped publication timestamps."""
        if "static_at" in self._training and "static_at" not in table:
            raise ValueError("Expected static_at as supplied during fitting")
        known = self._training.index.intersection(table.index)
        observed = table.loc[known, self._training.columns]
        if (observed != self._training.loc[known]).to_numpy().any():
            raise ValueError("Static values changed for a training ID")

    def _encode(self, table: pd.DataFrame) -> np.ndarray:
        """Builds numeric features once per distinct series."""
        values = table[list(self.numeric)].to_numpy(dtype=float)
        with np.errstate(over="ignore"):
            scaled = (values - self._means) / self._spreads
        if not np.isfinite(scaled).all():
            raise ValueError("Scaled static values exceed float64 range")
        parts = [scaled]
        for key, levels in self._levels:
            labels = table[key]
            if isinstance(labels.iloc[0], str) != isinstance(levels[0], str):
                raise ValueError(f"Category type changed for {key}")
            codes = pd.Categorical(labels, categories=levels).codes
            if self.unknown == "error" and (codes < 0).any():
                raise ValueError(f"Unknown category for {key}")
            parts.append(codes[:, None] == np.arange(len(levels)))
        return np.column_stack(parts)

    def transform(self, data: DataSource) -> pd.DataFrame:
        """Appends fixed numeric features to history or an unlabeled panel.

        Args:
            data: Rows with ds, the fitted source columns, and optional
                unique_id. Include static_at if supplied during fitting.

        Returns:
            A new frame with the original index, row order and columns,
            followed by the fitted feature_names. New IDs use the same scales
            and vocabulary as the training series.

        Raises:
            ValueError: For malformed values, changed training attributes,
                late publications, name collisions or disallowed categories.
        """
        frame = read_data(data)
        _check_output_names(frame, self.feature_names)
        ids, table = _attributes(frame, self.numeric, tuple(self.categories))
        self._check_training_ids(table)
        values = self._encode(table)[table.index.get_indexer(ids)]
        fixed = pd.DataFrame(
            values, columns=self.feature_names, index=frame.index
        )
        result = pd.concat([frame, fixed], axis=1)
        result.attrs = frame.attrs
        return result

    def inverse_transform(self, data: DataSource) -> pd.DataFrame:
        """Recovers source attributes and removes the generated columns.

        Args:
            data: Output of transform, optionally stripped of raw attributes.
                Keep ds, unique_id and any static_at values.

        Returns:
            A copy with missing source columns appended. Retained source
            values and training attributes are exact. Recovered numeric
            values for new series are subject to floating-point rounding.

        Raises:
            ValueError: For malformed features, changed attributes or omitted
                unknown labels that cannot be inferred from all-zero rows.
        """
        frame = read_data(data)
        ids, encoded = _attributes(frame, self.feature_names, ())
        values = encoded[list(self.feature_names)].to_numpy(dtype=float)
        positions = encoded.index.get_indexer(ids)
        result = frame.drop(columns=list(self.feature_names))
        known = self._training.index.intersection(encoded.index)
        for index, key in enumerate(self.numeric):
            if key in result:
                continue
            with np.errstate(over="ignore"):
                decoded = values[:, index] * self._spreads[index]
                decoded += self._means[index]
            decoded[encoded.index.get_indexer(known)] = self._training.loc[
                known, key
            ]
            result[key] = decoded[positions]
        start = len(self.numeric)
        for key, labels in self._levels:
            block = values[:, start : start + len(labels)]
            start += len(labels)
            if (
                not np.isin(block, [0, 1]).all()
                or (block.sum(axis=1) > 1).any()
            ):
                raise ValueError(f"Invalid one-hot encoding for {key}")
            if key in result:
                continue
            if not block.any(axis=1).all():
                raise ValueError(f"Cannot recover unknown labels for {key}")
            result[key] = np.asarray(labels, dtype=object)[
                block.argmax(axis=1)[positions]
            ]
        _, table = _attributes(result, self.numeric, tuple(self.categories))
        self._check_training_ids(table)
        if not np.allclose(self._encode(table), values, rtol=1e-14, atol=1e-14):
            raise ValueError("Encoded features disagree with static attributes")
        result.attrs = frame.attrs
        return result

    def save(self, path: str | os.PathLike[str]) -> None:
        """Saves settings and one training attribute row per ID in JSON."""
        _static_archive.save(
            path,
            self._training,
            numeric=self.numeric,
            categorical=tuple(self.categories),
            unknown=self.unknown,
            scale=self._scale,
        )

    @classmethod
    @_remote.reads
    def load(
        cls, path: str | os.PathLike[str], *, sha256: str | None = None
    ) -> "StaticEncoder":
        """Rebuilds a fitted encoder from a previously saved JSON archive."""
        frame, config = _static_archive.load(path)
        return fit_static_encoder(frame, **config)


def _check_output_names(frame: pd.DataFrame, features: tuple[str, ...]) -> None:
    """Prevents overwriting raw columns, including an earlier encoding."""
    collisions = set(features).intersection(frame.columns)
    if collisions:
        raise ValueError(
            f"Static output columns already exist: {sorted(collisions)}"
        )


def fit_static_encoder(
    training: DataSource,
    *,
    numeric: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    unknown: str = "error",
    scale: bool = True,
) -> StaticEncoder:
    """Fits numeric scaling and one-hot encoding on training IDs only.

    Args:
        training: Training history or a dated table of series attributes.
            Each ID must have constant values. Optional static_at records the
            latest release of any selected attribute and must precede that
            series' first ds. If supplied, y must be fully observed.
        numeric: Finite continuous columns to append as floats.
        categorical: Complete string or integer columns to one-hot encode.
        unknown: Either "error" for unseen labels or "ignore" to set every
            indicator of the affected field to zero for new IDs.
        scale: Center and divide numeric columns by their training population
            standard deviation. Constant fields use a divisor of one.

    Returns:
        A fitted encoder that accepts both training and new series.

    Raises:
        TypeError: If a column group is not a sequence of names.
        ValueError: For invalid settings, missing attributes or invalid rows.
    """
    numeric = _ragged.names(numeric)
    categorical = _ragged.names(categorical)
    columns = numeric + categorical
    if (
        not columns
        or any(
            not isinstance(key, str)
            or not key.strip()
            or key in _RESERVED
            or key.endswith("_at")
            for key in columns
        )
        or len(set(columns)) != len(columns)
    ):
        raise ValueError("Expected distinct static covariate names")
    if unknown not in ("error", "ignore") or not isinstance(scale, bool):
        raise ValueError(
            "Expected unknown='error' or 'ignore' and boolean scale"
        )
    frame = read_data(training)
    if "y" in frame and _numbers(frame["y"]).isna().any():
        raise ValueError("Fit on observed training rows only")
    _, table = _attributes(frame, numeric, categorical)
    levels = _ragged.vocabulary(table, categorical)
    features = tuple(f"static_num_{key}" for key in numeric) + tuple(
        f"static_cat_{index}_{key}"
        for key, labels in levels
        for index in range(len(labels))
    )
    _check_output_names(frame, features)
    means, spreads = _scales(table, numeric, scale)
    return StaticEncoder(
        numeric, unknown, features, levels, means, spreads, table, scale
    )
