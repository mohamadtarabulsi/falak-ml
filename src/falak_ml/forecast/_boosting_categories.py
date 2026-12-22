# SPDX-License-Identifier: SUL-1.0
"""Preserves categorical identity through chronological design splits."""

from collections import abc
import dataclasses
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _ragged
from falak_ml.forecast.data import read_data


@dataclasses.dataclass(frozen=True)
class Codec:
    """Carries raw label IDs until released training rows can be selected.

    Temporary positive IDs pass through numeric lag matrices. Zero marks a
    horizon exclusion. Each learner builds its own native category codes only
    after filtering by release, split, lead and training weight.
    """

    known: tuple[str, ...] = ()
    past: tuple[str, ...] = ()
    labels: _ragged.Vocabulary = ()

    def encode(self, frame: pd.DataFrame, *, future=False) -> pd.DataFrame:
        """Leaves invalid future labels for rejection after lead masking."""
        if not self.labels:
            return frame
        result = frame.copy()
        for name, levels in self.labels:
            if future and (name not in self.known or name not in result):
                continue
            if name not in result:
                raise ValueError(f"Missing categorical feature {name}")
            codes = pd.Categorical(result[name], categories=levels).codes
            codes = codes.astype(np.int64) + 1
            # Pandas considers True, 1.0 and 1 equal for some index types.
            if not isinstance(levels[0], str):
                values = result[name].astype(object)
                valid = values.map(
                    lambda value: isinstance(value, numbers.Integral)
                    and not isinstance(value, bool)
                )
                codes[~valid.to_numpy(dtype=bool)] = 0
            if not future and (codes == 0).any():
                raise ValueError(f"Unknown category for {name}")
            result[name] = np.where(codes == 0, -1, codes)
        return result

    def schema(self, schema: _ragged.Schema) -> _ragged.Schema:
        """Retains the original calendar and release checks at inference."""
        if not self.labels:
            return schema
        return _DynamicSchema(
            schema.freq,
            schema.known,
            schema.static,
            schema.past,
            schema.vocabulary,
            schema.known_by_horizon,
            codec=self,
            original=schema,
        )

    def indices(self, offset: int, schema: _ragged.Schema):
        """Finds positions in the design after removing static indicators."""
        start = offset - len(schema.static) - len(schema.past)
        for name in self.past:
            yield start + schema.past.index(name)
        for name in self.known:
            yield offset + schema.known.index(name)


@dataclasses.dataclass(frozen=True)
class _DynamicSchema(_ragged.Schema):
    """Encodes new raw frames once, before constructing lagged inputs."""

    codec: Codec = dataclasses.field(kw_only=True)
    original: _ragged.Schema = dataclasses.field(kw_only=True)

    def history(self, data) -> pd.DataFrame:
        """Checks and encodes histories for transfers and updates."""
        return self.original.history(self.codec.encode(read_data(data)))

    def future(self, data, expected, origin, leads=()) -> pd.DataFrame:
        """Validates only the known labels needed at the requested leads."""
        raw = self.codec.encode(read_data(data), future=True)
        return self.original.future(raw, expected, origin, leads)


def prepare(
    frame: pd.DataFrame,
    known: abc.Sequence[str],
    past: abc.Sequence[str],
    categorical_known: abc.Sequence[str],
    categorical_past: abc.Sequence[str],
    sample_weight: str | None,
):
    """Extends the numeric design without allowing categorical role overlap."""
    scheduled = _ragged.names(categorical_known)
    observed = _ragged.names(categorical_past)
    fields = scheduled + observed
    reserved = (
        "unique_id",
        "ds",
        "y",
        "known_at",
        "available_at",
        sample_weight,
    )
    if any(
        not isinstance(key, str) or not key.strip() or key in reserved
        for key in fields
    ) or len(set(fields)) != len(fields):
        raise ValueError("Expected distinct categorical feature names")
    known = _ragged.names(known)
    past = _ragged.names(past)
    if set(fields).intersection(known + past):
        raise ValueError("Categorical and numeric roles must be distinct")
    codec = Codec(scheduled, observed, _ragged.vocabulary(frame, fields))
    return codec, codec.encode(frame), known + scheduled, past + observed
