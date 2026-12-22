# SPDX-License-Identifier: SUL-1.0
"""Knows what common actions are worth and which of them to aim for."""

from collections import abc
import re

import numpy as np

# What one action is worth when the user gives no weights of their own.
_WORTH = {
    10.0: (
        "buy bought purchase purchased order ordered transaction paid rent "
        "rented booked subscribe subscribed"
    ),
    5.0: "cart addtocart addedtocart basket addtobasket",
    3.0: (
        "like liked love loved save saved favorite favorited share shared "
        "comment commented follow followed repost reposted reply replied "
        "download downloaded"
    ),
    1.0: (
        "click clicked open opened view viewed see saw visit visited watch "
        "watched listen listened play played read"
    ),
    0.0: "unlike unliked unfollow unfollowed cancel canceled cancelled skip",
    -10.0: (
        "hide hid hidden dislike disliked block blocked report reported "
        "return returned mute muted notinterested"
    ),
}
WORTH = {
    word: value for value, words in _WORTH.items() for word in words.split()
}
# Fewer events than this can't show whether a method works.
_FEWEST = 100


def plain(name) -> str:
    """Reduces a name to its letters and digits in any alphabet."""
    return re.sub(r"[\W_]", "", str(name).casefold())


def values(
    actions: abc.Sequence[str], weights: abc.Mapping[str, float] | None
) -> tuple[np.ndarray, list[str]]:
    """Gives each action a value and lists those that had to be guessed."""
    given = {
        plain(name): float(value) for name, value in (weights or {}).items()
    }
    unknown = set(given).difference(map(plain, actions))
    if unknown:
        raise ValueError(
            f"weights name actions that never occur: {sorted(unknown)}. The "
            f"table has {list(actions)}"
        )
    found, guessed = [], []
    for name in actions:
        word = plain(name)
        if word not in given and word not in WORTH:
            guessed.append(name)
        found.append(given.get(word, WORTH.get(word, 1.0)))
    return np.array(found), guessed


def goals(
    actions: abc.Sequence[str],
    codes: np.ndarray,
    worth: np.ndarray,
    chosen: str | abc.Sequence[str] | None,
) -> np.ndarray:
    """Marks the actions that a recommendation should bring about."""
    if chosen is not None:
        names = [chosen] if isinstance(chosen, str) else list(chosen)
        wanted = np.isin([*map(plain, actions)], [*map(plain, names)])
        if not wanted.any():
            raise ValueError(f"goal {names} isn't one of {list(actions)}")
        return wanted
    counts = np.bincount(codes, minlength=len(actions))
    enough = worth[(counts >= _FEWEST) & (worth > 0)]
    if not (worth > 0).any():
        raise ValueError("Give at least one action a weight above zero")
    return worth == enough.max() if len(enough) else worth > 0
