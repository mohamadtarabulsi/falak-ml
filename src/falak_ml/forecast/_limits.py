# SPDX-License-Identifier: SUL-1.0
"""The error for a model that outgrows the file format without objects."""

import contextlib
import inspect
import pathlib


class TooLarge(ValueError):
    """Tells a saved size apart from a model that numbers cannot describe."""


def depth() -> int:
    """Counts the calls from here up to the line that called save."""
    package = pathlib.Path(__file__).parents[1]
    files = [call.filename for call in inspect.stack(context=0)[1:]]
    inside = [
        name == contextlib.__file__ or package in pathlib.Path(name).parents
        for name in files
    ]
    return [*inside, False].index(False) + 1
