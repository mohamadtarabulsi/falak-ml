# SPDX-License-Identifier: SUL-1.0
"""Keeps what was known up to one moment, and the methods trained on it."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from falak_ml.recommend import _log

# Later part of the events that teaches how to combine methods.
SHARE = 0.1


class Context:
    """Events up to one moment with everything that was learned from them.

    Attributes:
        log: The events.
        items: One row per item position with what is known about it.
        seed: Fixes every random choice.
        past: Whether later events exist and are kept for a test.
    """

    def __init__(
        self,
        log: _log.Log,
        items: pd.DataFrame | None = None,
        seed: int = 0,
        past: bool = False,
    ):
        self.log = log
        self.items = pd.DataFrame(index=log.items) if items is None else items
        self.seed = seed
        self.past = past
        self._fitted: dict[Any, Any] = {}

    def fitted(self, method) -> Any:
        """Trains a method unless the same one was trained before."""
        if method not in self._fitted:
            self._fitted[method] = method.fit(self)
        return self._fitted[method]

    def earlier(self, share: float = SHARE) -> tuple["Context", _log.Log]:
        """Splits off the latest events, which then serve as answers.

        Nothing is earlier if almost all events have the same time.
        """
        moment = self.log.time[int(len(self.log) * (1 - share))]
        before = Context(self.log.before(moment), self.items, self.seed, True)
        return before, self.log.since(moment)

    @property
    def now(self) -> float:
        """Time of the last event."""
        return float(self.log.time[-1])

    def cached(self, name: str, make: abc.Callable[[], Any]) -> Any:
        """Returns a value that is worked out once."""
        if name not in self._fitted:
            self._fitted[name] = make()
        return self._fitted[name]

    @property
    def liked(self) -> sparse.csr_matrix:
        """Marks what each customer chose at least once."""
        log = self.log
        return self.cached("liked", lambda: log.pairs(log.value > 0))

    @property
    def done(self) -> sparse.csr_matrix:
        """Marks what each customer already bought."""
        return self.cached("done", lambda: self.log.pairs(self.log.done))

    @property
    def disliked(self) -> sparse.csr_matrix:
        """Marks what each customer turned down."""
        log = self.log
        return self.cached("disliked", lambda: log.pairs(log.value < 0))

    @property
    def seen(self) -> sparse.csr_matrix:
        """Marks every pair with any event."""
        log = self.log
        return self.cached(
            "seen", lambda: log.pairs(np.ones(len(log), dtype=bool))
        )
