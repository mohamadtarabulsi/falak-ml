# SPDX-License-Identifier: SUL-1.0
"""Read the series IDs of a panel without merging different ones."""

import numpy as np
import pandas as pd


def _mixed(ids: pd.Series, kind: str) -> ValueError:
    """Explains IDs that can't all be read as text or as integers."""
    message = "unique_id must contain only strings or only integers"
    if ids.isna().any():
        message += f". Rows without unique_id: {ids.isna().sum()}"
    elif kind == "mixed-integer":
        message += ". Convert the column with astype(str)"
    return ValueError(message)


def _check(text: pd.Series) -> None:
    """Rejects blank labels and labels that only differ by a space."""
    # Dense blocks need one string check per run of equal labels. Avoid a
    # full change scan for unsorted or date-major input.
    labels = text.to_numpy()
    if len(labels) > 1 and labels[0] == labels[1]:
        labels = labels[np.r_[True, labels[1:] != labels[:-1]]]
    if any(
        not key or key.strip() != key or not key.isprintable()
        for key in pd.unique(labels)
    ):
        raise ValueError("Expected nonempty unique_id without outer whitespace")


def series_ids(data: pd.DataFrame) -> pd.Series | str:
    """Prevents missing IDs and collisions when converting IDs to text."""
    if "unique_id" not in data:
        return "series"
    ids = data["unique_id"]
    if isinstance(ids.dtype, pd.CategoricalDtype):
        ids = ids.astype(object)
    kind = pd.api.types.infer_dtype(ids, skipna=False)
    if kind not in {"string", "integer"} or (
        isinstance(ids.dtype, pd.api.extensions.ExtensionDtype)
        and ids.isna().any()
    ):
        raise _mixed(ids, kind)
    plain = kind == "string" and ids.dtype == pd.Series([""]).dtype
    text = ids if plain else ids.astype(str)
    _check(text)
    return text
