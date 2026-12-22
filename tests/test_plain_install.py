# SPDX-License-Identifier: SUL-1.0
"""Import each package without the libraries that an extra brings."""

import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
_NEED_MORE = (
    "checks",
    "effects",
    "forecast",
    "forecast.polars_state",
    "groups",
    "recommend",
    "survival",
    "tables",
)
_CODE = """
import importlib, json, sys
sys.modules[sys.argv[1]] = None  # Python's way to say: not installed.
said = {}
for name in sys.argv[2:]:
    try:
        importlib.import_module("falak_ml." + name)
    except ModuleNotFoundError as error:
        said[name] = [str(error), error.name, str(error.__cause__)]
print(json.dumps(said))
"""


def _said(library: str, *names: str) -> dict[str, list[str]]:
    """Collects the errors of a fresh Python that lacks one library."""
    run = subprocess.run(
        [sys.executable, "-c", _CODE, library, *names],
        capture_output=True,
        check=True,
        text=True,
    )
    return json.loads(run.stdout)


def _libraries() -> list[str]:
    """Reads what the forecast extra installs, as names to import."""
    with _PYPROJECT.open("rb") as file:
        extras = tomllib.load(file)["project"]["optional-dependencies"]
    found = {line.partition(">")[0] for line in extras["forecast"]}
    return sorted("sklearn" if x == "scikit-learn" else x for x in found)


@pytest.mark.parametrize("library", _libraries())
def test_packages_name_the_extra_to_install(library):
    """Python's own sentence stays as the cause."""
    said = _said(library, *_NEED_MORE)
    assert tuple(said) == _NEED_MORE
    for message, name, cause in said.values():
        assert f"needs {library}. Install it with python -m pip" in message
        assert '"falak-ml[forecast]"' in message
        assert name == library
        assert library in cause and "falak-ml" not in cause


def test_the_rest_works_after_a_plain_install():
    """Splits, leakage checks and model cards need NumPy and SciPy only."""
    names = ("cv", "features", "leakage", "lockbox", "modelcard", "monitoring")
    assert not _said("pandas", *names)
    assert not _said("sklearn", *names)
