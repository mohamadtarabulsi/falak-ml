# SPDX-License-Identifier: SUL-1.0
"""Answers questions with a fitted algorithm, whichever way it was made."""

import dataclasses
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd

from falak_ml.forecast import objects
from falak_ml.recommend import _catalog
from falak_ml.recommend import _context
from falak_ml.recommend import _log
from falak_ml.recommend import _reasons
from falak_ml.recommend import _steps


@dataclasses.dataclass(frozen=True, eq=False)
class Fitted:
    """Events with the steps that were chosen for them."""

    context: _context.Context
    steps: _steps.Steps
    columns: dict[str, str]
    notes: list[str]


class Served:
    """Recommends, explains, saves and loads."""

    check_task = "recommend"  # The checks that checks.check_model runs.

    def __init__(self):
        self._fit: Any = None

    @property
    def _state(self) -> Any:
        if self._fit is None:
            raise ValueError("Call fit first")
        return self._fit

    def recommend(self, customers=None, count: int = 10) -> pd.DataFrame:
        """Lists the items each customer should see next.

        Args:
            customers: One customer or several. All known ones by default.
                New customers get items that are popular lately.
            count: Items per customer.

        Returns:
            One row per customer and rank with the item, its score and the
            reason.
        """
        if count < 1:
            raise ValueError("count must be at least 1")
        context, steps = self._state.context, self._state.steps
        log = context.log
        if customers is None:
            customers = log.customers
        elif not pd.api.types.is_list_like(customers):
            customers = [customers]
        names = pd.Index(customers).unique()
        columns = ["place", "customer", "rank", "item", "score", "reason"]
        parts = [pd.DataFrame(columns=columns)] if names.empty else []
        for places, run in steps.runs(context, self._find(names), count, names):
            found = run.lists
            parts.append(
                pd.DataFrame(
                    {
                        "place": places[found.row],
                        "customer": names[places[found.row]],
                        "rank": found.place() + 1,
                        "item": log.items[found.item],
                        "score": found.score,
                        "reason": _reasons.explain(found, steps.sources),
                    }
                )
            )
        table = pd.concat(parts).sort_values("place", kind="stable")
        return table.drop(columns="place").reset_index(drop=True)

    def _find(self, names: pd.Index) -> np.ndarray:
        """Finds customers. The blank last row stands for unknown ones."""
        known = self._state.context.log.customers
        found = _log.find(known, names)
        return np.where(found < 0, len(known), found)

    def explain(self, customer, count: int = 10) -> pd.DataFrame:
        """Shows how the list of one customer came about.

        Args:
            customer: The customer.
            count: Length of the list.

        Returns:
            One row per item that was considered, with its rank on the list,
            the methods that suggested it, the chance of each action where it
            was predicted, the score, and a note on every filter or rule that
            left it out or moved it.
        """
        state, names = self._state, pd.Index([customer])
        runs = state.steps.runs(state.context, self._find(names), count, names)
        *_, (_, run) = runs
        return _reasons.table(run, state.steps)

    def similar(self, item, count: int = 10) -> pd.DataFrame:
        """Lists the items most often chosen by the same customers.

        Args:
            item: Item to compare with.
            count: Number of similar items.

        Returns:
            One row per item with its similarity from 0 to 1, best first.
        """
        context = self._state.context
        place = _log.positions(context.log, [item])[0]
        values = context.fitted(_catalog.method("similar")).similar(place)
        best = np.argsort(-values, kind="stable")[:count]
        best = best[values[best] > 0]
        return pd.DataFrame(
            {"item": context.log.items[best], "similarity": values[best]}
        )

    def save(self, path: str | Path) -> None:
        """Stores the fitted algorithm with its events in one file."""
        self._state  # pylint: disable=pointless-statement
        objects.save_object(self, path)

    @classmethod
    def load(cls, path: str | Path, *, trusted: bool = False) -> Self:
        """Opens a saved algorithm.

        Args:
            path: File written by save.
            trusted: Confirms that you trust whoever wrote the file, as it
                holds Python objects that can run code.
        """
        result = objects.load_object(path, trusted=trusted)
        if not isinstance(result, cls):
            raise ValueError(f"Expected a saved {cls.__name__}")
        return result
