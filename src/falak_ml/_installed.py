# SPDX-License-Identifier: SUL-1.0
"""Says what to install when a package needs more than NumPy and SciPy.

Packages that work with tables of data import this module before their own
modules. It looks for the libraries without loading them, so it costs no time.
"""

from importlib import util

# The first missing one is named, so the best known comes first.
for _name in ("pandas", "sklearn", "joblib", "cloudpickle"):
    if util.find_spec(_name) is None:
        raise ModuleNotFoundError(
            f"This part of Falak ML needs {_name}. Install it with "
            'python -m pip install "falak-ml[forecast]" or, to predict a '
            'column of a table, "falak-ml[tables]".',
            name=_name,
        ) from ModuleNotFoundError(f"No module named {_name!r}", name=_name)
