# SPDX-License-Identifier: SUL-1.0
"""Aligns historical covariates for direct and chain classifiers."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _boosting_categories as dynamic
from falak_ml.forecast import _class_categories as categories
from falak_ml.forecast import _ragged
from falak_ml.forecast import _validation

LagMap = abc.Mapping[str, abc.Sequence[int]]
_Columns = tuple[tuple[str, int], ...]


def _columns(
    keys: tuple[str, ...], spec: LagMap | None, *, past: bool
) -> _Columns:
    """Keeps column order stable irrespective of the input mapping order."""
    if spec is None:
        spec = {}
    name = "past_lags" if past else "known_lags"
    if not isinstance(spec, abc.Mapping) or any(
        not isinstance(key, str) or key not in keys for key in spec
    ):
        raise ValueError(f"Expected {name} to map declared columns to lags")
    pairs = []
    for key in keys:
        if not past and key not in spec:
            continue
        values = spec.get(key, (1,))
        if (
            not isinstance(values, abc.Sequence)
            or isinstance(values, (str, bytes))
            or not values
        ):
            raise ValueError(f"Expected nonempty lag sequence in {name}")
        offsets = tuple(_validation.positive(i, name) for i in values)
        if len(set(offsets)) != len(offsets):
            raise ValueError(f"Expected distinct lags in {name}")
        pairs.extend((key, offset) for offset in offsets)
    return tuple(pairs)


@dataclasses.dataclass(frozen=True)
class History:
    """One-based offsets from each common published prefix."""

    past: _Columns
    known: _Columns
    codec: dynamic.Codec

    @classmethod
    def make(
        cls, past, known, past_lags, known_lags, codec=dynamic.Codec()
    ) -> "History":
        """Validates optional lag overrides and additional plan history."""
        return cls(
            _columns(_ragged.names(past), past_lags, past=True),
            _columns(_ragged.names(known), known_lags, past=False),
            codec,
        )

    def layout(self, start, selected, width) -> categories.Layout:
        """Locates nominal inputs around calendar and chain flags."""
        fields = dict(self.codec.labels)
        scheduled = [
            (start + i, key) for i, key in enumerate(selected) if key in fields
        ]
        lagged = [
            (i - width, key)
            for i, (key, _) in enumerate(self.past + self.known)
            if key in fields
        ]
        return categories.Layout(tuple(scheduled + lagged), self.codec.labels)

    @property
    def minimum(self) -> int:
        """Returns the shortest published prefix containing every feature."""
        return max((lag for _, lag in self.past + self.known), default=0)

    def observed(
        self,
        history: pd.DataFrame,
        schema: _ragged.Schema,
        size: int,
        count: int,
    ) -> np.ndarray:
        """Returns covariates indexed by series and last released position."""
        columns = self.past + self.known
        fixed = schema.fixed(history).reshape(size, count, -1)
        if not columns:
            return fixed
        # The design only selects prefixes of length at least self.minimum.
        # Leave shorter rows undefined instead of wrapping into future data.
        values = np.full((size, count, len(columns)), np.nan)
        for index, (key, lag) in enumerate(columns):
            raw = history[key].to_numpy(dtype=float).reshape(size, count)
            values[:, lag - 1 :, index] = raw[:, : count - lag + 1]
        return np.concatenate((values, fixed), axis=-1)

    def eligible(
        self,
        times: np.ndarray | None,
        published: np.ndarray,
        dates: np.ndarray,
        size: int,
    ) -> np.ndarray:
        """Checks historical plan publication separately from target plans."""
        mask = np.ones((size, len(dates)), dtype=bool)
        if times is not None:
            for lag in {offset for _, offset in self.known}:
                mask &= times[:, published - lag] < dates
        return mask
