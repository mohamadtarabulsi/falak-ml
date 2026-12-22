# SPDX-License-Identifier: SUL-1.0
"""Tell the person who waits what a long run is doing."""

from collections import abc
import contextlib
import contextvars
import sys
import time
from typing import TypeVar

_TITLES = {
    "validation_seconds": "Testing {count} on past dates",
    "calibration_seconds": "Measuring the range of {count} on later dates",
    "refit_seconds": "Training {count} on all rows",
}
_Item = TypeVar("_Item")
_WRITE: contextvars.ContextVar[abc.Callable[[str], None] | None] = (
    contextvars.ContextVar("falak_progress", default=None)
)


def _to_stderr(text: str) -> None:
    """Writes one line apart from the results, which go to stdout."""
    print(text, file=sys.stderr, flush=True)


@contextlib.contextmanager
def _writer(write: abc.Callable[[str], None] | None) -> abc.Iterator[None]:
    token = _WRITE.set(write)
    try:
        yield
    finally:
        _WRITE.reset(token)


def shown(
    wanted: bool | abc.Callable[[str], None] = True,
) -> contextlib.AbstractContextManager[None]:
    """Sends the messages of the block to stderr, a function or nowhere."""
    if callable(wanted):
        return _writer(wanted)
    return _writer(_to_stderr if wanted else None)


def say(text: str) -> None:
    """Writes one message if the person asked to see them."""
    write = _WRITE.get()
    if write is not None:
        write(text)


def _took(seconds: float) -> str:
    """Writes a measured time."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    return f"{seconds // 60:.0f} min {seconds % 60:.0f} s"


def each(
    models: abc.Mapping[str, _Item], stage: str
) -> abc.Iterator[tuple[str, _Item]]:
    """Yields the models of one stage and says how long each one took.

    Loops inside such a loop stay silent.
    """
    write = _WRITE.get()
    if write is None:
        yield from models.items()
        return
    total = len(models)
    count = f"{total} model" + "s" * (total != 1)
    write(_TITLES[stage].format(count=count))
    with shown(False):
        for place, (name, model) in enumerate(models.items(), start=1):
            start = time.perf_counter()
            yield name, model
            took = _took(time.perf_counter() - start)
            write(f"  {place} of {total}  {name}, {took}")
