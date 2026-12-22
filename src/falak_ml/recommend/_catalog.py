# SPDX-License-Identifier: SUL-1.0
"""Lists the methods to pick from by name."""

from collections import abc
import dataclasses
from typing import Any

import pandas as pd

from falak_ml.recommend import _alike
from falak_ml.recommend import _context
from falak_ml.recommend import _ease
from falak_ml.recommend import _factors
from falak_ml.recommend import _filters
from falak_ml.recommend import _linked
from falak_ml.recommend import _log
from falak_ml.recommend import _own
from falak_ml.recommend import _sequence
from falak_ml.recommend import _simple
from falak_ml.recommend import _steps
from falak_ml.recommend import _trial


@dataclasses.dataclass(frozen=True)
class _Entry:
    method: Any
    about: str
    extra: str = ""
    default: bool = True


_ENTRIES = {
    "popular": _Entry(
        _simple.Popular(), "The items most customers chose, for everyone"
    ),
    "popular-lately": _Entry(
        _simple.Popular(0.05), "The most chosen items in the latest events"
    ),
    "similar": _Entry(
        _linked.Together(), "Items chosen by the same customers (cosine)"
    ),
    "ease": _Entry(
        _ease.Ease(), "Learns how strongly each choice speaks for others"
    ),
    "alike": _Entry(
        _alike.Alike(), "What customers with similar choices chose"
    ),
    "learned": _Entry(
        _steps.Worth(), "Learns from several methods what customers choose next"
    ),
    "worth": _Entry(
        _steps.UsualWorth(),
        "Like learned, but adds up the chance of every action times its worth",
    ),
    "sar": _Entry(
        _linked.Together("jaccard", 30.0),
        "Like similar, but recent and stronger actions count more",
        default=False,
    ),
    "followed": _Entry(
        _linked.Followed(),
        "What others chose soon after the customer's latest choices",
        default=False,
    ),
    "again": _Entry(
        _simple.Again(),
        "What the customer chose before, for repeat purchases",
        default=False,
    ),
    "newest": _Entry(
        _simple.Newest(), "The items that came out last", default=False
    ),
    "als": _Entry(
        _factors.Als(),
        "Describes customers and items by a few numbers (implicit ALS)",
        "recommend",
        default=False,
    ),
    "bpr": _Entry(
        _factors.Bpr(),
        "Like als, but learns to put chosen items first (BPR)",
        "recommend",
        default=False,
    ),
    "sasrec": _Entry(
        _sequence.Next(),
        "A small neural network that reads choices in order (SASRec)",
        "recommend-order",
        default=False,
    ),
}
# These put the items of several methods in a learned order.
_LEARNED = ("learned", "worth")
BASELINE = "popular"
DEFAULT = "default"


def models() -> pd.DataFrame:
    """Returns the methods that Recommender can compare.

    Returns:
        One row per method with its name, what it does, the extra to install
        and whether it is compared by default.
    """
    rows = [
        {
            "name": name,
            "description": entry.about,
            "extra": entry.extra,
            "default": entry.default,
        }
        for name, entry in _ENTRIES.items()
    ]
    return pd.DataFrame(rows)


def method(name: str) -> Any:
    """Returns one method that suggests items."""
    single = [key for key in _ENTRIES if key not in _LEARNED]
    if name not in single:
        raise ValueError(f"Unknown method: {name}. Pick from {single}")
    return _ENTRIES[name].method


@dataclasses.dataclass(frozen=True)
class _Default:
    """Compares the usual methods on known events and uses the best."""

    repeat: bool

    def choose(self, context: _context.Context) -> _steps.Steps:
        """Tests the methods without any later event."""
        methods = _usual(self.repeat, context.log)
        trial = _trial.prepare(context, 0.2, 10, self.repeat)
        return methods[_trial.compare(trial, methods).best]


def _named(name: str, repeat: bool) -> Any:
    """Returns the steps behind one name."""
    if name == DEFAULT:
        return _Default(repeat)
    if name not in _ENTRIES:
        raise ValueError(f"Unknown model: {name}. Pick from {list(_ENTRIES)}")
    entry = _ENTRIES[name].method
    if name in _LEARNED:
        methods = tuple((name, item) for item, name in _steps.EVIDENCE.items())
        return _steps.Steps(methods, _filter(repeat), entry)
    return _alone(name, entry, repeat)


def _filter(repeat: bool) -> tuple[Any, ...]:
    return () if repeat else (_filters.Bought(),)


def _alone(name: str, single: Any, repeat: bool) -> _steps.Steps:
    """Uses the list of one method as it is."""
    return _steps.Steps(((name, single),), _filter(repeat))


def _usual(repeat: bool, log: _log.Log) -> dict[str, Any]:
    """Returns the methods that are compared by default."""
    names = [name for name, entry in _ENTRIES.items() if entry.default]
    if len(log.actions) == 1:
        # With one action it would be the same as learned.
        names.remove("worth")
    if repeat:
        names.append("again")
    return {name: _named(name, repeat) for name in names}


def _plugged(name: str, own: Any, repeat: bool) -> Any:
    """Accepts a name, a pipeline or the user's own code."""
    if isinstance(own, str):
        return _named(own, repeat)
    if hasattr(own, "steps"):
        return own.steps
    return _alone(name, _own.wrap(name, own), repeat)


def chosen(
    wanted: abc.Iterable[str] | abc.Mapping | None, repeat: bool, log: _log.Log
) -> dict[str, Any]:
    """Finds methods by name and always adds the most popular items."""
    if wanted is None:
        return _usual(repeat, log)
    if isinstance(wanted, str):
        wanted = [wanted]
    if not isinstance(wanted, abc.Mapping):
        wanted = {name: name for name in wanted}
    found = {name: _plugged(name, own, repeat) for name, own in wanted.items()}
    return {BASELINE: _named(BASELINE, repeat)} | found
