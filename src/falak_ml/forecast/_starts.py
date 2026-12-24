# SPDX-License-Identifier: SUL-1.0
"""Say which function takes series that start on different dates."""

from collections import abc
import contextlib
from typing import Any


def _accepts(prepare: abc.Callable[[], Any]) -> bool:
    try:
        prepare()
    except ValueError:
        return False
    return True


@contextlib.contextmanager
def advice(relaxed: abc.Callable[[], Any], instead: str) -> abc.Iterator[None]:
    """Names another function if different first dates are all that is wrong.

    Args:
        relaxed: Reads the same rows, but allows different first dates. It
            only runs after a refusal.
        instead: The function that takes such series, with its verb.

    Raises:
        ValueError: The refusal of the enclosed block, with the advice.
    """
    try:
        yield
    except ValueError as error:
        if not _accepts(relaxed):
            raise
        reason = str(error).rstrip(".")
        raise ValueError(
            f"{reason}. {instead} series that start on different dates."
        ) from error
