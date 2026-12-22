# SPDX-License-Identifier: SUL-1.0
"""Loads boosting libraries, which can be installed and still not start."""

import importlib
import importlib.util
import sys
import types
import warnings

_FIXES = {
    "darwin": "On a Mac, install OpenMP with: brew install libomp",
    "linux": "Install OpenMP, on Debian or Ubuntu with: "
    "apt-get install libgomp1",
    "win32": "Install the Microsoft Visual C++ Redistributable",
}


def load(name: str) -> types.ModuleType:
    """Imports a boosting library and explains a failure.

    LightGBM and XGBoost need OpenMP, which macOS and small Linux images don't
    include. Without it they raise their own errors, not an ImportError.

    Args:
        name: Module to import, such as lightgbm.

    Returns:
        The module.

    Raises:
        ImportError: The library is missing or can't start.
    """
    package = name.partition(".")[0]
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ImportError(
            f"Install {package} with: python -m pip install {package}"
        ) from error
    except Exception as error:
        fix = _FIXES.get(sys.platform, "Reinstall it")
        raise ImportError(
            f"{package} is installed but can't start. {fix}. "
            f"The reason was: {_first_line(error)}"
        ) from error


def _first_line(error: Exception) -> str:
    """Shortens an error that lists every folder it searched."""
    lines = str(error).strip().splitlines() or [type(error).__name__]
    return lines[0]


def usable(name: str) -> bool:
    """Checks that an installed library starts, and warns if it doesn't."""
    if importlib.util.find_spec(name) is None:
        return False
    try:
        load(name)
    except ImportError as error:
        warnings.warn(f"Continuing without {name}. {error}", stacklevel=2)
        return False
    return True
