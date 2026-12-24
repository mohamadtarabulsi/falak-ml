# SPDX-License-Identifier: SUL-1.0
"""Reads the column that says what was done and the one that it may change."""

import dataclasses

import numpy as np
import pandas as pd

_NO = frozenset("0 no n false f none off control untreated without".split())
_YES = frozenset("1 yes y true t on treated treatment test with".split())


@dataclasses.dataclass(frozen=True)
class Reading:
    """A column turned into numbers.

    Attributes:
        name: Column name.
        labels: The two values, untreated or negative first. Empty for
            amounts.
    """

    name: str
    labels: tuple = ()

    @property
    def two(self) -> bool:
        """Whether the column has two values instead of amounts."""
        return bool(self.labels)

    def numbers(self, values: pd.Series) -> np.ndarray:
        """Returns 0 and 1 for two values, or the amounts."""
        if not self.two:
            return pd.to_numeric(values).to_numpy(dtype=float)
        codes = pd.Index(self.labels).get_indexer(values)
        if (codes < 0).any():
            raise ValueError(
                f"{self.name!r} has a value other than {self.labels[0]!r} "
                f"and {self.labels[1]!r}"
            )
        return codes.astype(float)


def _ordered(name: str, found: list, positive, option: str) -> tuple:
    """Puts the value that means yes last."""
    if positive is not None:
        if positive not in found:
            raise ValueError(f"No row of {name!r} has the value {positive!r}")
        return tuple(sorted(found, key=lambda value: value == positive))
    if all(isinstance(value, (int, float, np.number)) for value in found):
        return tuple(sorted(found))
    words = [str(value).strip().lower() for value in found]
    for known, last in ((_NO, False), (_YES, True)):
        hits = [word in known for word in words]
        if sum(hits) == 1:
            first = hits.index(not last)
            return found[first], found[1 - first]
    raise ValueError(
        f"{name!r} holds {found[0]!r} and {found[1]!r}. Say which one means "
        f"yes, with {option}={found[0]!r} or {option}={found[1]!r}."
    )


def read(values: pd.Series, positive=None, option: str = "treated") -> Reading:
    """Tells a yes or no column from a column of amounts.

    Args:
        values: Column without gaps.
        positive: Value that means yes, or None to recognize it.
        option: Argument to name in the message when that fails.
    """
    name = str(values.name)
    found = sorted(values.unique().tolist(), key=str)
    if len(found) < 2:
        raise ValueError(
            f"Every row has the same value of {name!r}, so there is nothing "
            "to compare"
        )
    if len(found) == 2:
        return Reading(name, _ordered(name, found, positive, option))
    if positive is not None or not pd.api.types.is_numeric_dtype(values):
        raise ValueError(
            f"{name!r} has {len(found)} different values. Keep only the rows "
            "of the two that you want to compare."
        )
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"Expected finite numbers in {name!r}")
    return Reading(name)
