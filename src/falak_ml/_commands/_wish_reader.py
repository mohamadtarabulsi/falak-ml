# SPDX-License-Identifier: SUL-1.0
"""Finds the column that a wish is about with a small language model.

The wish stands in front of the table. Each column is a marker, its name and
three of its values, and a last one stands for none of the columns. The model
gives a score at each marker. It was trained on 20,000 wishes for public
tables and runs on this computer.
"""

from __future__ import annotations

from collections import abc
import functools
import importlib
import importlib.util
import os
import pathlib
import re
import typing

import numpy as np

if typing.TYPE_CHECKING:
    import pandas as pd

FOLDER = "FALAK_ML_READER"
_LIBRARIES = ("onnxruntime", "tokenizers", "huggingface_hub")
_FILES = ("reader.onnx", "tokenizer.json")
_REPOSITORY = "mohamadtarabulsi/falak-ml-reader"
_REVISION = "91008e38ff1b52798b1c00b77e2ed1be22aed16f"

# The model learned with these sizes, counted in parts of words.
_LONGEST = 1024
_WISH = 48
_NAME = 20
_VALUES = 3
_NONE = ("none of these", ())
# Wider tables don't fit, so each part of them is read first.
_MOST = 100
_KEPT = 3


def _shown(value: object) -> str:
    """Writes a value as a file holds it, so 3 instead of 3.0."""
    whole = isinstance(value, float) and value.is_integer()
    return str(int(value) if whole else value)[:40]


def samples(frame: pd.DataFrame) -> list[tuple[str, list[str]]]:
    """Returns the name and the first different values of each column."""
    return [
        (
            str(name),
            [
                _shown(value)
                for value in frame[name].dropna().drop_duplicates()[:_VALUES]
            ],
        )
        for name in frame
    ]


def installed() -> bool:
    """Says whether the libraries that run the model are there."""
    return all(importlib.util.find_spec(name) for name in _LIBRARIES)


def _fetched(hub: typing.Any, options: dict) -> str:
    """Downloads the model into the cache of the Hub.

    Raises:
        OSError: If that fails.
    """
    try:
        return hub.snapshot_download(_REPOSITORY, **options)
    # The Hub client raises errors of several libraries for a lost network.
    except Exception as error:
        raise OSError(f"{_REPOSITORY} can't be fetched: {error}") from error


def _folder() -> pathlib.Path:
    """Returns the folder with the model, and fetches it the first time.

    Raises:
        OSError: If it isn't there and can't be fetched.
    """
    if own := os.environ.get(FOLDER):
        return pathlib.Path(own)
    hub = importlib.import_module("huggingface_hub")
    options = {"revision": _REVISION, "allow_patterns": _FILES}
    try:
        found = hub.snapshot_download(
            _REPOSITORY, local_files_only=True, **options
        )
    except hub.errors.LocalEntryNotFoundError:
        print("Fetching the language model that reads your words (200 MB) ...")
        found = _fetched(hub, options)
    return pathlib.Path(found)


class Reader:
    """The model and the way it cuts words."""

    def __init__(self, folder: pathlib.Path):
        runtime = importlib.import_module("onnxruntime")
        tokenizers = importlib.import_module("tokenizers")
        self._model = runtime.InferenceSession(
            str(folder / _FILES[0]), providers=["CPUExecutionProvider"]
        )
        self._cutter = tokenizers.Tokenizer.from_file(str(folder / _FILES[1]))
        self._start, self._end, self._mark = map(
            self._cutter.token_to_id, ("[CLS]", "[SEP]", "[unused0]")
        )

    def _cut(self, text: str, most: int) -> list[int]:
        """Turns a text into numbers."""
        return self._cutter.encode(text, add_special_tokens=False).ids[:most]

    def line(
        self,
        wish: str,
        file: str,
        columns: abc.Sequence[tuple[str, abc.Sequence[str]]],
    ) -> tuple[list[int], list[int]]:
        """Writes the wish and the table as the model learned to read them.

        Returns:
            Numbers of the parts of words, and the place of each marker.
        """
        ids = [self._start, *self._cut(f"wanted: {wish}", _WISH - 2)]
        name = re.sub(r"\.\w+$", "", file)[:60]
        ids += [self._end, *self._cut(name, _NAME)]
        room = (_LONGEST - _WISH - 24) // len(columns) - 1
        room = max(6, min(40, room))
        places = []
        for column, values in columns:
            places.append(len(ids))
            shown = "; ".join(values)
            text = f" {column[:60]} = {shown}"
            ids += [self._mark, *self._cut(text, room)]
        return [*ids[: _LONGEST - 1], self._end], places

    def chances(
        self,
        wish: str,
        file: str,
        columns: abc.Sequence[tuple[str, abc.Sequence[str]]],
    ) -> np.ndarray:
        """Returns the chance of each column, and last that of none."""
        ids, places = self.line(wish, file, [*columns, _NONE])
        tokens = np.array([ids], dtype=np.int64)
        found = self._model.run(
            None,
            {"input_ids": tokens, "attention_mask": np.ones_like(tokens)},
        )[0]
        scores = found[0, places].astype(float)
        weights = np.exp(scores - scores.max())
        return weights / weights.sum()


@functools.lru_cache(maxsize=1)
def opened() -> Reader:
    """Opens the model once."""
    return Reader(_folder())


def chances(
    wish: str, file: str, columns: list[tuple[str, list[str]]]
) -> np.ndarray:
    """Says how likely the wish is about each column of a table.

    Args:
        wish: What someone wants to know, in their words.
        file: Name of the file.
        columns: Result of samples().

    Returns:
        The chance of each column, and last that of none of them.
    """
    reader = opened()
    if len(columns) <= _MOST:
        return reader.chances(wish, file, columns)
    kept = []
    for start in range(0, len(columns), _MOST):
        part = reader.chances(wish, file, columns[start : start + _MOST])
        kept += [start + place for place in np.argsort(-part[:-1])[:_KEPT]]
    found = np.zeros(len(columns) + 1)
    found[[*kept, -1]] = chances(wish, file, [columns[n] for n in kept])
    return found
