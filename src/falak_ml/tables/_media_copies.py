# SPDX-License-Identifier: SUL-1.0
"""Finds rows that share a photo or a text, or a close copy of one."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph
from sklearn.feature_extraction import text as text_features

from falak_ml.tables import _media_cells
from falak_ml.tables import _media_photos

# Different photos stayed below 0.9 in our tests, except under a fixed camera:
# the same plate with one more item, and some meals in the same bowl.
_SAME_PHOTO = 0.95
# Share of three-word sequences in common.
_SAME_TEXT = 0.8
_SHORTEST = 20
_MOST = 20_000
_BLOCK = 1_000

_Links = list[np.ndarray]


def _exact(cells: pd.Series) -> _Links:
    """Links each row to the first row with the same file."""
    first: dict[str, int] = {}
    links = []
    for row, cell in enumerate(cells):
        short = cell.words is not None and len(cell.words.split()) < _SHORTEST
        for mark in () if short else cell.prints:
            links.append((first.setdefault(mark, row), row))
    return [np.array(links).reshape(-1, 2)]


def _numbered(links: _Links, count: int) -> np.ndarray:
    """Gives rows that are linked, also through others, the same number."""
    left, right = np.concatenate(links).T
    graph = sparse.coo_array(
        (np.ones(len(left), dtype=bool), (left, right)), shape=(count, count)
    )
    return csgraph.connected_components(graph, directed=False)[1]


def _shared(values: pd.Series | np.ndarray) -> np.ndarray:
    """Links each row to the first row with the same value."""
    codes, distinct = pd.factorize(values)
    first = np.full(len(distinct), -1)
    first[codes[::-1]] = np.arange(len(codes))[::-1]
    return np.column_stack([first[codes], np.arange(len(codes))])


def _alike(vectors, rows: np.ndarray, least: float) -> _Links:
    """Links rows whose vectors have a large product.

    Args:
        vectors: One vector of length 1 per photo or text.
        rows: Row of the table that each vector belongs to.
        least: Smallest product that counts as a copy.
    """
    if not 1 < len(rows) <= _MOST:
        return []
    links = []
    for start in range(0, len(rows), _BLOCK):
        products = vectors[start : start + _BLOCK] @ vectors.T
        left, right = sparse.coo_array(products >= least).coords
        pairs = np.column_stack([left + start, right])
        # A thousand copies of one photo would fill the memory with pairs.
        links.append(rows[_shared(_numbered([pairs], len(rows)))])
    return links


def _photos(cells: pd.Series) -> _Links:
    """Links rows with photos of nearly the same outline."""
    outlines = [mark for cell in cells for mark in cell.outlines]
    counts = [len(cell.outlines) for cell in cells]
    rows = np.repeat(np.arange(len(cells)), counts)
    if not outlines:
        return []
    marks = _media_photos.distinctive(np.stack(outlines))
    return _alike(marks, rows, _SAME_PHOTO)


def _texts(cells: pd.Series) -> _Links:
    """Links rows whose texts share most three-word sequences."""
    texts = [cell.words or "" for cell in cells]
    long = [len(text.split()) >= _SHORTEST for text in texts]
    rows = np.flatnonzero(long)
    if len(rows) == 0:
        return []
    marks = text_features.HashingVectorizer(
        ngram_range=(3, 3),
        n_features=2**20,
        alternate_sign=False,
        binary=True,
        token_pattern=r"\w+",
    ).transform(texts[row] for row in rows)
    return _alike(marks, rows, _SAME_TEXT)


def groups(
    frame: pd.DataFrame, extra: pd.Series | None = None
) -> np.ndarray | None:
    """Numbers sets of rows that are linked by copies.

    Args:
        frame: Table whose media columns have been read.
        extra: Groups named by the user, which are kept whole too.

    Returns:
        One number per row, or nothing when no two rows share a file.
    """
    links = []
    for name in frame:
        cells = frame[name]
        if _media_cells.holds_cells(cells):
            links += [*_exact(cells), *_photos(cells), *_texts(cells)]
    if not any((pairs[:, 0] != pairs[:, 1]).any() for pairs in links):
        return None
    if extra is not None:
        links.append(_shared(extra))
    return _numbered(links, len(frame))


def joined(*labels: pd.Series | np.ndarray) -> np.ndarray:
    """Numbers sets of rows that share any of several labels."""
    return _numbered([_shared(each) for each in labels], len(labels[0]))
