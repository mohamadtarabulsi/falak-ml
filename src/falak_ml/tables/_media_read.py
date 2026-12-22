# SPDX-License-Identifier: SUL-1.0
"""Reads the photos, documents and texts of a table into numbers."""

from collections import abc
from concurrent import futures
import copy
import dataclasses
import hashlib
import pathlib
import sys
import time

import numpy as np
import pandas as pd

from falak_ml.tables import _media_cells
from falak_ml.tables import _media_embed
from falak_ml.tables import _media_photos
from falak_ml.tables import _media_store
from falak_ml.tables import _media_texts
from falak_ml.tables import media_settings

READS = {"image": "images", "document": "text", "text": "text"}
UNREAD = ("input", "row", "file", "problem")
_THREADS = 4
# Files and texts handled at once.
_FILES = 32
_TEXTS = 1024
_LONG = 60.0


@dataclasses.dataclass(frozen=True, eq=False)
class _Found:
    """What one file holds, or why it couldn't be read."""

    print: str = ""
    words: str | None = None
    looks: np.ndarray | None = None
    outline: np.ndarray | None = None
    vector: np.ndarray | None = None
    problem: str | None = None


def _hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _each(function: abc.Callable, items: abc.Iterable) -> list:
    """Applies a function to every item in threads, keeping the order."""
    with futures.ThreadPoolExecutor(_THREADS) as pool:
        return list(pool.map(function, items))


def _attempt(
    function: abc.Callable, items: abc.Sequence
) -> tuple[dict, dict[object, _Found]]:
    """Separates results from items that failed, with the reason."""

    def attempt(item):
        try:
            return function(item)
        # Readers of broken files can raise almost anything.
        except Exception as error:  # pylint: disable=broad-exception-caught
            return _Found(problem=str(error) or type(error).__name__)

    results = dict(zip(items, _each(attempt, items)))
    bad = {
        item: result
        for item, result in results.items()
        if isinstance(result, _Found)
    }
    return {key: results[key] for key in results if key not in bad}, bad


def _given(found: list[_Found], part: str) -> list:
    """Lists one attribute of the files that have it."""
    values = [getattr(item, part) for item in found]
    return [value for value in values if value is not None]


def _mean(values: list) -> np.ndarray | None:
    return np.mean(values, axis=0) if values else None


def _cell(found: list[_Found]) -> _media_cells.Cell:
    """Combines the files of one cell."""
    good = [item for item in found if item.problem is None]
    words = _given(good, "words")
    return _media_cells.Cell(
        "\n".join(words) if words else None,
        _mean(_given(good, "looks")),
        _mean(_given(good, "vector")),
        tuple(_given(good, "print")),
        tuple(_given(good, "outline")),
    )


def _run(
    model: _media_embed.Embedder, inputs: abc.Mapping[str, list]
) -> dict[str, np.ndarray]:
    """Averages the vectors of the parts of each photo or text."""
    keys = [key for key, parts in inputs.items() for _ in parts]
    flat = [part for parts in inputs.values() for part in parts]
    rows: dict[str, list] = {key: [] for key in inputs}
    for start in range(0, len(flat), model.batch):
        chosen = slice(start, start + model.batch)
        ready = _each(model.prepare, flat[chosen])
        for key, row in zip(keys[chosen], model.run(ready)):
            rows[key].append(row)
    return {
        key: np.mean(value, axis=0, dtype=np.float32)
        for key, value in rows.items()
    }


def _vectors(
    model: _media_embed.Embedder,
    store: _media_store.Store,
    inputs: abc.Mapping[str, list],
) -> dict[str, np.ndarray]:
    """Runs a model on contents that the cache doesn't hold.

    Args:
        model: Pretrained model.
        store: Cache.
        inputs: Photos or passages by the hash of their content.
    """
    if model.key is None:
        return _run(model, inputs)
    kept = store.read(model.key, list(inputs))
    found = {
        key: np.frombuffer(value, dtype=np.float32)
        for key, value in kept.items()
    }
    new = _run(model, {key: inputs[key] for key in inputs if key not in found})
    store.write(model.key, {key: new[key].tobytes() for key in new})
    return found | new


def _unread(name: str, rows: list[list], found: dict) -> list[tuple]:
    """Lists the files of one column that couldn't be read, once each."""
    listed = {}
    for number, row in enumerate(rows):
        for item in row:
            if found[item].problem is not None and item not in listed:
                shown = item if isinstance(item, str) else "(in the table)"
                listed[item] = (name, number, shown, found[item].problem)
    return list(listed.values())


class _Clock:
    """Tells once how long a slow run will take."""

    def __init__(self, name: str, count: int):
        self._name = name
        self._count = count
        self._began: float | None = None
        self._first = 0

    def passed(self, done: int) -> None:
        """Estimates the rest from everything but the first batch.

        The first batch also loads the model.
        """
        if self._count == 0:
            return
        now = time.perf_counter()
        if self._began is None:
            self._began, self._first = now, done
            return
        left = self._count - done
        seconds = (now - self._began) / (done - self._first) * left
        if seconds > _LONG:
            print(
                f"Reading {self._name}: about {seconds / 60:.1f} minutes for "
                f"{left:,} more files or texts. Set cache in MediaSettings "
                "to do this once.",
                file=sys.stderr,
            )
            self._count = 0


class Reader:
    """Turns file names and texts into cells of numbers and words."""

    def __init__(
        self,
        settings: media_settings.MediaSettings,
        roles: abc.Mapping[str, str],
    ):
        """Finds a model for each kind of column.

        Args:
            settings: Choices of the user.
            roles: image, document or text by column name.
        """
        self.settings = settings
        self.notes: dict[str, str] = {}
        self.roles = dict(roles)
        needed = {READS[role] for role in roles.values()}
        self._models = {reads: self._choose(reads) for reads in needed}

    def _choose(self, reads: str):
        """Fixes the revision, or explains why no model can be used."""
        chosen = getattr(self.settings, reads)
        if chosen is None or callable(chosen):
            return chosen
        model = media_settings.find(chosen, reads)
        default = chosen == media_settings.DEFAULTS[reads]
        if default and not _media_embed.installed(model):
            extra = media_settings.EXTRAS[model.library]
            self.notes[reads] = (
                "a pretrained model could read more: python -m pip install "
                f"'falak-ml[{extra}]'"
            )
            return None
        try:
            return _media_embed.pinned(model)
        except ValueError as error:
            if not default:
                raise
            self.notes[reads] = f"no pretrained model: {error}"
            return None

    def keep(self, names: abc.Collection[str]) -> "Reader":
        """Returns a reader for some of the columns."""
        kept = copy.copy(self)
        kept.roles = {
            name: role for name, role in self.roles.items() if name in names
        }
        return kept

    def model_name(self, role: str) -> str | None:
        """Names the pretrained model for a role, if there is one."""
        model = self._models[READS[role]]
        return "your own model" if callable(model) else model and model.name

    def _started(self, reads: str) -> _media_embed.Embedder:
        return _media_embed.load(self._models[reads], self.settings.device)

    def _embed(self, reads: str, store, inputs) -> dict[str, np.ndarray]:
        """Returns a vector per content hash, or nothing without a model."""
        if self._models[reads] is None:
            return {}
        return _vectors(self._started(reads), store, inputs)

    def _photos(self, items, files, store) -> dict:
        """Reads a batch of photos."""

        def opened(item):
            content = files.load(item)
            return _hash(content), *_media_photos.open_photo(content)

        good, bad = _attempt(opened, items)
        inputs = {mark: [photo] for mark, photo, _ in good.values()}
        vectors = self._embed("images", store, inputs)
        return bad | {
            item: _Found(
                mark,
                None,
                _media_photos.look(photo, size),
                _media_photos.outline(photo),
                vectors.get(mark),
            )
            for item, (mark, photo, size) in good.items()
        }

    def _texts(self, items, load, store) -> dict:
        """Reads a batch of texts, which load returns by item."""
        good, bad = _attempt(lambda item: _media_texts.tidy(load(item)), items)
        most = self.settings.most_passages
        marks = {
            item: f"{_hash(text.encode())}/{most}"
            for item, text in good.items()
        }
        inputs = {
            marks[item]: _media_texts.passages(text, most)
            for item, text in good.items()
        }
        vectors = self._embed("text", store, inputs)
        return bad | {
            item: _Found(marks[item], text, vector=vectors.get(marks[item]))
            for item, text in good.items()
        }

    def _document(self, item, files) -> str:
        """Loads a file and returns its text."""
        content = files.load(item)
        return _media_texts.read(content, self.settings.scans)

    def _all(self, role: str, items: list, files, store) -> dict:
        """Reads every distinct item once, a batch at a time."""
        size = _FILES
        if role == "text":
            model = self._models["text"]
            size = self._started("text").batch if model else _TEXTS
        found: dict = {}
        clock = _Clock(role + "s", len(items))
        for start in range(0, len(items), size):
            batch = items[start : start + size]
            if role == "image":
                found |= self._photos(batch, files, store)
            elif role == "document":
                found |= self._texts(
                    batch, lambda item: self._document(item, files), store
                )
            else:
                found |= self._texts(batch, str, store)
            clock.passed(start + len(batch))
        return found

    def read(
        self, frame: pd.DataFrame, folder: pathlib.Path | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Replaces media columns by columns of cells.

        Args:
            frame: Table with the columns named in roles.
            folder: Folder of the file that the table came from.

        Returns:
            A new table, and the files that couldn't be read with the reason.
        """
        chosen = (self.settings.folder, folder, ".")
        folders = [pathlib.Path(item) for item in chosen if item is not None]
        files = _media_cells.Files(
            folders, self.settings.allow_urls, self.settings.only_in
        )
        store = _media_store.Store(self.settings.cache)
        changed, unread = frame.copy(deep=False), []
        for name, role in self.roles.items():
            rows = [_items(cell, role) for cell in frame[name]]
            items = list(dict.fromkeys(item for row in rows for item in row))
            found = self._all(role, items, files, store)
            cells = np.empty(len(rows), dtype=object)
            cells[:] = [_cell([found[item] for item in row]) for row in rows]
            changed[name] = pd.Series(cells, index=frame.index)
            unread += _unread(name, rows, found)
        return changed, pd.DataFrame(unread, columns=UNREAD)


def _items(cell, role: str) -> list:
    """Lists the files of a cell, or its text."""
    if role != "text":
        return _media_cells.pieces(cell)
    blank = pd.isna(cell) or str(cell).strip().lower() in _media_cells.BLANK
    return [] if blank else [str(cell)]
