# SPDX-License-Identifier: SUL-1.0
"""Expected shapes and values of the arrays in a regression archive."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _forest_pack
from falak_ml.forecast import _input_scales_io as input_scales
from falak_ml.forecast import _ragged
from falak_ml.forecast import _sklearn_archive
from falak_ml.forecast import _target_change
from falak_ml.forecast import pooled_features
from falak_ml.forecast.regression import _Regression

DTYPE = np.dtype("<f8")


def widths(model: _Regression) -> tuple[int, int]:
    """Counts channels without expanding a potentially large feature grid."""
    spec = model.spec
    if not isinstance(spec, pooled_features.Features):
        return len(spec.lags) + 2 * len(spec.windows) + len(spec.ewm), 0
    config = spec.config
    channels = len(config.lags) + len(config.fixed) * len(config.windows)
    channels += len(config.prefix) + int(config.ewm is not None)
    moments = 3 if "std" in config.prefix else 2 * int("mean" in config.prefix)
    return channels, moments


def _expanding(running: np.ndarray) -> None:
    """Checks the counts and moments behind expanding statistics."""
    if not running.size:
        return
    count = running[:, 0]
    if (
        (count < running.shape[1] - 1).any()
        or (np.floor(count) != count).any()
        or (count >= 2**53).any()
        or (running[:, 2:] < 0).any()
    ):
        raise ValueError("Invalid expanding statistics")


def _labels(block: np.ndarray) -> None:
    """Checks that each series belongs to exactly one category."""
    if not np.isin(block, [0, 1]).all() or (block.sum(axis=1) != 1).any():
        raise ValueError("Invalid one-hot category state")


@dataclasses.dataclass(frozen=True)
class Layout:
    """Binds each numerical array to its expected shape in the archive."""

    model: _Regression
    schema: _ragged.Schema
    ids: tuple[str, ...]
    leads: abc.Sequence[int]
    counts: tuple[int, ...]
    origin: pd.Timestamp
    reserved: frozenset[str]

    tree_sizes: tuple[int, ...] = ()
    average: bool = False
    splits: int | None = None
    engine: str = ""
    compact: bool = False
    sizes: tuple[int, ...] = ()
    changes: tuple[int, bool] | None = None

    @property
    def _extra(self) -> int:
        """Counts numeric and encoded side channels."""
        width = len(self.schema.past) + len(self.schema.static)
        return width + sum(len(levels) for _, levels in self.schema.vocabulary)

    @property
    def width(self) -> int:
        """Counts the features presented to each estimator."""
        channels, _ = widths(self.model)
        width = channels + self._extra + len(self.schema.known)
        width += int(self.model.strategy == "stacked")
        if self.changes and self.changes[1]:
            changes = _target_change.earlier(self.model.spec, self.changes[0])
            width += len(changes)
        return width + 7 * int(self.model.calendar)

    def _trees(self) -> dict[str, tuple[int, ...]]:
        """Describes full rows of tree nodes or their packed columns."""
        count = sum(self.tree_sizes)
        if self.splits is None:
            return {"nodes": (count, 3)}
        sizes = (count, self.splits, count - self.splits)
        return {
            name: (size,)
            for name, size in zip(_forest_pack.NAMES, sizes, strict=True)
        }

    def dtype(self, name: str) -> np.dtype:
        """Returns the stored type, a little-endian double by default."""
        small = {} if self.splits is None else _forest_pack.dtypes(self.width)
        return small.get(name, DTYPE)

    def shapes(
        self, *, context_only: bool = False
    ) -> dict[str, tuple[int, ...]]:
        """Defines the storage order of the arrays."""
        size = len(self.ids)
        channels, moments = widths(self.model)
        arrays = {
            "reference": (size,),
            "center": (size, 1),
            "scale": (size, 1),
            "tail": (size, self.model.spec.width - self.compact),
            "last": (size, channels),
            "extra": (size, self._extra),
            "running": (size, moments),
        }
        arrays.update(input_scales.shapes(self.schema, size))
        if context_only:
            return arrays
        if self.sizes:
            return _sklearn_archive.shapes(arrays, self.sizes, self.width)
        if self.tree_sizes:
            return dict(arrays, **self._trees(), intercept=(len(self.counts),))
        weights = (len(self.counts), self.width)
        arrays.update(mean=weights, deviation=weights, coef=weights)
        return dict(arrays, intercept=(len(self.counts),))

    def validate(
        self, arrays: dict[str, np.ndarray], *, context_only: bool = False
    ) -> None:
        """Checks dimensions and numerical invariants needed to advance lags."""
        for key, shape in self.shapes(context_only=context_only).items():
            if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
                message = f"Invalid {key} array, expected finite {shape}"
                raise ValueError(message)
        if (arrays["scale"] <= 0).any() or (
            not context_only
            and not self.tree_sizes
            and (arrays["deviation"] <= 0).any()
        ):
            raise ValueError("Expected positive scales")
        if not context_only:
            _sklearn_archive.validate(self.model.estimator, arrays)
        if not self.model.scale and (
            arrays["center"].any() or (arrays["scale"] != 1).any()
        ):
            raise ValueError("Unexpected target scaling")
        with np.errstate(over="ignore", invalid="ignore"):
            offset = arrays["reference"] - arrays["center"][:, 0]
            scaled = offset / arrays["scale"][:, 0]
        if not np.array_equal(scaled, arrays["tail"][:, -1]):
            raise ValueError("Reference differs from the last observation")

        input_scales.check(self.schema, arrays)
        _expanding(arrays["running"])
        start = len(self.schema.past) + len(self.schema.static)
        for _, levels in self.schema.vocabulary:
            _labels(arrays["extra"][:, start : start + len(levels)])
            start += len(levels)
