# SPDX-License-Identifier: SUL-1.0
"""Checks when recipes share one copy of published weights."""

import functools
import gc
import pathlib
import weakref

import cloudpickle
import pytest

from falak_ml.forecast import _pretrained_weights

_ID = "authors/network"


class _Network:
    """Stands in for weights that take a gigabyte."""


def _load(checkpoint, revision, device, *, half=False) -> _Network:
    del checkpoint, revision, device, half
    return _Network()


def _recipe(*args, **options) -> _pretrained_weights.Weights:
    return _pretrained_weights.Weights(
        functools.partial(_load, *args, **options)
    )


def test_one_copy() -> None:
    """Two recipes of the same commit use one network, until both are gone."""
    first, second = _recipe(_ID, "a", "cpu"), _recipe(_ID, "a", "cpu")
    assert first() is second() is first()
    network = weakref.ref(first())
    del first
    gc.collect()
    assert network() is second()
    del second
    gc.collect()
    assert network() is None


@pytest.mark.parametrize(
    "other",
    [
        _recipe(_ID, "b", "cpu"),
        _recipe(_ID, "a", "cuda"),
        _recipe(_ID, "a", "cpu", half=True),
        _recipe("authors/other", "a", "cpu"),
    ],
)
def test_different_weights(other: _pretrained_weights.Weights) -> None:
    """Another commit, device or number type loads its own network."""
    recipe = _recipe(_ID, "a", "cpu")
    assert recipe() is not other()


def test_local_files(tmp_path: pathlib.Path) -> None:
    """Files behind a path can change, so its network stays with one recipe."""
    first, second = (_recipe(tmp_path, None, "cpu") for _ in range(2))
    assert first() is first() is not second()
    network = weakref.ref(first())
    del first
    gc.collect()
    assert network() is None


def test_failed_load() -> None:
    """A failed download is tried again."""
    results = iter([OSError("offline"), _Network()])

    def load(name):
        del name
        result = next(results)
        if isinstance(result, OSError):
            raise result
        return result

    recipe = _pretrained_weights.Weights(functools.partial(load, _ID))
    with pytest.raises(OSError, match="offline"):
        recipe()
    assert isinstance(recipe(), _Network)


def test_copies_without_weights() -> None:
    """An object file names the weights, and its reader loads them again."""
    recipe = _recipe(_ID, "a", "cpu")
    recipe()
    copy = cloudpickle.loads(cloudpickle.dumps(recipe))
    assert isinstance(copy, _pretrained_weights.Weights)
    assert copy._held is None  # pylint: disable=protected-access
    assert isinstance(copy(), object)
