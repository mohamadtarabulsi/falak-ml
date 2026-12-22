# SPDX-License-Identifier: SUL-1.0
"""Every command starts without optional packages and explains itself."""

import subprocess
import sys

import pytest

import falak_ml
from falak_ml import _arguments
from falak_ml import _commands

_START = """
import sys
for name in ("pandas", "sklearn", "joblib", "mcp"):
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


def test_program_without_a_command_shows_where_to_start(tmp_path):
    result = _run(folder=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "falak-ml auto sales.csv --horizon 14" in result.stdout
    # Automatic mode comes before the commands that need more knowledge.
    assert result.stdout.index("    auto ") < result.stdout.index("    train ")


def test_version_names_the_program(tmp_path):
    result = _run("--version", folder=tmp_path)
    assert result.stdout == f"falak-ml {falak_ml.__version__}\n"


@pytest.mark.parametrize("name", _commands.MODULES)
def test_help_needs_no_optional_package(name, tmp_path):
    result = _run(name, "--help", folder=tmp_path)
    assert result.returncode == 0, result.stderr
    # A server names a new folder for each of its results.
    option = {"serve": "--folder", "find": "words"}.get(name, "--output")
    assert option in result.stdout


def test_a_missing_package_is_named_with_its_install_line(tmp_path):
    (tmp_path / "sales.csv").write_text("Date,Sales\n2026-01-01,1\n")
    result = _run("auto", "sales.csv", "--horizon", "1", folder=tmp_path)
    assert result.returncode == 2
    assert 'python -m pip install "falak-ml[forecast]"' in result.stderr


def test_the_server_names_its_own_install_line(tmp_path):
    result = _run("serve", folder=tmp_path)
    assert result.returncode == 2
    assert 'python -m pip install "falak-ml[assistant]"' in result.stderr
