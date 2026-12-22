# SPDX-License-Identifier: SUL-1.0
"""Every command starts without optional packages and explains itself."""

import subprocess
import sys

import pytest

from falak_ml import _arguments
from falak_ml import _commands

_START = """
import sys
for name in ("pandas", "sklearn", "joblib"):
    sys.modules[name] = None
from falak_ml import __main__
sys.argv = ["falak-ml", *{arguments!r}]
__main__.main()
"""


def _run(*arguments: str, folder) -> subprocess.CompletedProcess:
    """Runs the program as if only NumPy and SciPy were installed."""
    return subprocess.run(
        [sys.executable, "-c", _START.format(arguments=arguments)],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )


def test_every_command_is_listed_with_its_purpose():
    overview = _arguments.build_parser(None).format_help()
    for name in _commands.MODULES:
        assert name in overview


@pytest.mark.parametrize("name", _commands.MODULES)
def test_help_needs_no_optional_package(name, tmp_path):
    result = _run(name, "--help", folder=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout


def test_a_missing_package_is_named_with_its_install_line(tmp_path):
    (tmp_path / "sales.csv").write_text("Date,Sales\n2026-01-01,1\n")
    result = _run("auto", "sales.csv", "--horizon", "1", folder=tmp_path)
    assert result.returncode == 2
    assert "python -m pip install 'falak-ml[forecast]'" in result.stderr
