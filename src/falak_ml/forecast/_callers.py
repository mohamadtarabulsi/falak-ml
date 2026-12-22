# SPDX-License-Identifier: SUL-1.0
"""Finds the line of the user's own code that a warning is about."""

import inspect
import pathlib


def depth() -> int:
    """Counts the calls between a warning and the user's line of code."""
    package = pathlib.Path(__file__).parents[1]
    calls = inspect.stack(context=0)[1:]
    inside = [package in pathlib.Path(call.filename).parents for call in calls]
    return [*inside, False].index(False) + 1
