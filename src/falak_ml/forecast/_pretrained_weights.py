# SPDX-License-Identifier: SUL-1.0
"""Lets recipes that use the same published weights share one network."""

from collections import abc
import functools
import threading
from typing import Any
import weakref


class _Held:
    """Keeps a network alive for as long as any recipe refers to it."""

    def __init__(self, network: Any):
        self.network = network


_HELD: weakref.WeakValueDictionary[Any, _Held] = weakref.WeakValueDictionary()
_LOCK = threading.Lock()


class Weights:
    """Loads a network on first use, once for all recipes of the same weights.

    The memory is free again when the last recipe that used it is gone. Copies
    and object files hold the loader without the network.
    """

    def __init__(self, loader: abc.Callable[[], Any]):
        """Remembers how to load the network.

        Args:
            loader: A partial of a module's load function. A repository ID,
                its commit and all other arguments identify the result. Files
                behind a local path can change, so such a network stays with
                its recipe.
        """
        self._loader = loader
        self._held: _Held | None = None

    def _key(self) -> tuple | None:
        """Identifies published weights. Local files belong to one recipe."""
        loader = self._loader
        if not isinstance(loader, functools.partial) or not isinstance(
            loader.args[0], str
        ):
            return None
        options = tuple(sorted(loader.keywords.items()))
        return loader.func, loader.args, options

    def _find(self) -> _Held:
        """Looks for a loaded copy before reading the files."""
        key = self._key()
        held = self._held or _HELD.get(key)
        if held is None:
            held = _Held(self._loader())
            if key is not None:
                _HELD[key] = held
        return held

    def __call__(self) -> Any:
        """Returns the network, reading its files the first time."""
        if self._held is None:
            with _LOCK:
                self._held = self._find()
        return self._held.network

    def __reduce__(self) -> tuple:
        return Weights, (self._loader,)
