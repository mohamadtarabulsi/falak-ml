# SPDX-License-Identifier: SUL-1.0
"""Loads optional libraries only when a method needs them."""

import importlib
from typing import Any


def load(module: str, extra: str) -> Any:
    """Imports a module or says how to install it."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(
            "This method needs an extra: "
            f"python -m pip install 'falak-ml[{extra}]'"
        ) from error
