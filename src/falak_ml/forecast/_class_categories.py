# SPDX-License-Identifier: SUL-1.0
"""Fits one nominal feature vocabulary per released classifier design."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _boosting_categories as dynamic
from falak_ml.forecast import _ragged
from falak_ml.forecast import classifier_validation as cv


def prepare(
    frame, known, past, categorical_known, categorical_past, sample_weight
):
    """Assigns temporary IDs only to historical labels before forming lags."""
    if "y" not in frame:
        raise ValueError("Expected the class label column y")
    codec, history, known, past = dynamic.prepare(
        frame.loc[frame["y"].notna()],
        known,
        past,
        categorical_known,
        categorical_past,
        sample_weight,
    )
    result = codec.encode(frame, future=True)
    for name in codec.past:
        # Future measurements are never inputs to a historical feature.
        result[name] = history[name].reindex(frame.index, fill_value=0)
    return codec, result, known, past


def encode_future(
    raw: pd.DataFrame, vocabularies: tuple[_ragged.Vocabulary, ...]
) -> None:
    """Encodes only the scheduled fields required by each forecast lead."""
    columns = {}
    for offset, labels in enumerate(vocabularies):
        if not labels:
            continue
        codec = dynamic.Codec(tuple(dict(labels)), (), labels)
        rows = slice(offset, None, len(vocabularies))
        values = codec.encode(raw.iloc[rows], future=True)
        for name, _ in labels:
            if name in values:
                if name not in columns:
                    columns[name] = np.zeros(len(raw), dtype=np.int64)
                columns[name][rows] = values[name].to_numpy()
    for name, codes in columns.items():
        raw[name] = codes


@dataclasses.dataclass(frozen=True)
class Encoder:
    """Maps temporary IDs to contiguous per-column codes after splitting."""

    columns: tuple[tuple[int, str, tuple[int, ...]], ...]
    categories: _ragged.Vocabulary

    def restore(self, values: np.ndarray) -> None:
        """Restores fitted IDs from locally encoded scenario values."""
        for index, name, ids in self.columns:
            if index >= 0:
                codes = values[:, index].astype(int)
                if (codes < 1).any() or (codes > len(ids)).any():
                    raise ValueError(f"Unknown category for {name}")
                values[:, index] = np.asarray(ids)[codes - 1]

    def matrix(self, values: np.ndarray, model=None, *, placeholder=False):
        """Expands nominal inputs or provides native categorical columns."""
        if not self.columns:
            return cv.matrix(model, values)
        native = cv.native_categories(model)
        columns = {}
        for index, name, ids in self.columns:
            ids = np.asarray(ids)
            raw = values[:, index]
            codes = np.searchsorted(ids, raw)
            if placeholder and index >= 0:
                codes.fill(-1)
            elif (codes >= len(ids)).any() or (ids[codes] != raw).any():
                raise ValueError(f"Unknown category for {name}")
            columns[index % values.shape[1]] = (codes, len(ids))
        if native:
            return cv.matrix(model, values, columns)
        pieces = []
        for index in range(values.shape[1]):
            if index in columns:
                codes, size = columns[index]
                pieces.append(codes[:, None] == np.arange(size))
            else:
                pieces.append(values[:, index])
        return np.column_stack(pieces)


def expand(
    rows: pd.DataFrame, names: tuple[str, ...], labels: _ragged.Vocabulary
) -> np.ndarray:
    """Recreates scheduled indicators from a saved logistic vocabulary."""
    levels = dict(labels)
    columns = tuple(
        (index, name, tuple(range(1, len(levels[name]) + 1)))
        for index, name in enumerate(names)
        if name in levels
    )
    return Encoder(columns, labels).matrix(rows[list(names)].to_numpy(float))


@dataclasses.dataclass(frozen=True)
class Layout:
    """Positions relative to the class lags or the fixed right-hand suffix."""

    columns: tuple[tuple[int, str], ...]
    labels: _ragged.Vocabulary

    def fit(self, train: np.ndarray) -> Encoder:
        """Learns distinct alphabets even for different lags of one field."""
        levels = dict(self.labels)
        columns = []
        categories = []
        for index, name in self.columns:
            ids = tuple(map(int, np.unique(train[:, index])))
            columns.append((index, name, ids))
            if index >= 0:
                categories.append(
                    (name, tuple(levels[name][i - 1] for i in ids))
                )
        return Encoder(tuple(columns), tuple(categories))
