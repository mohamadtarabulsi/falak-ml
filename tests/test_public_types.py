# SPDX-License-Identifier: SUL-1.0
"""Checks the types that an editor or a type checker shows to users."""

import ast
from importlib import metadata
import inspect
import os
import pathlib
import re
import subprocess
import sys
import types
import typing

import pandas as pd
import pytest

import falak_ml
from falak_ml import forecast
from tests import typed_user

_PACKAGE = pathlib.Path(falak_ml.__file__).parent
# Results of these names belong to optional packages, some without types.
_OUTSIDE = re.compile("plot_|arrow|distributed|load_object|mlflow|polars|spark")
# Users never see errors inside an installed package.
_CONFIG = """\
[mypy]
strict = True
[mypy-falak_ml.*]
ignore_errors = True
"""


def _mypy(folder: pathlib.Path, *files: pathlib.Path) -> str:
    """Checks files in strict mode and returns the output without colors."""
    config = folder / "mypy.ini"
    config.write_text(_CONFIG, encoding="utf-8")
    environment = dict(os.environ)
    if _PACKAGE.parent.name not in ("site-packages", "dist-packages"):
        environment["MYPYPATH"] = str(_PACKAGE.parent)
    cache = folder / "cache"
    command = [sys.executable, "-m", "mypy", "--no-color-output"]
    command += [f"--config-file={config}", f"--cache-dir={cache}"]
    result = subprocess.run(
        [*command, *map(str, files)],
        capture_output=True,
        check=False,
        cwd=folder,
        encoding="utf-8",
        env=environment,
    )
    return result.stdout + result.stderr


def test_types_survive_a_strict_checker(tmp_path):
    """Entry points keep their types and every public name is exported."""
    pytest.importorskip("mypy")
    try:
        metadata.version("pandas-stubs")
    except metadata.PackageNotFoundError:
        pytest.skip("Tables have no type without pandas-stubs")
    names = tmp_path / "names.py"
    shown = "".join(f"reveal_type(forecast.{x})\n" for x in forecast.__all__)
    names.write_text(f"from falak_ml import forecast\n{shown}", "utf-8")
    output = _mypy(tmp_path, pathlib.Path(typed_user.__file__), names)
    revealed = re.findall(
        r"^names\.py:.*: Revealed type is .(.*).$", output, re.MULTILINE
    )
    others = [
        line for line in output.splitlines() if "Revealed type is" not in line
    ]
    assert others == ["Success: no issues found in 2 source files"]
    assert len(revealed) == len(forecast.__all__)
    unknown = [
        name
        for name, kind in zip(forecast.__all__, revealed)
        if re.search("(^|-> )Any$", kind) and not _OUTSIDE.search(name)
    ]
    assert not unknown


def test_package_says_that_it_has_types():
    """Checkers ignore the annotations of a package without this file."""
    assert (_PACKAGE / "py.typed").is_file()


def test_overloads_repeat_the_real_signature():
    """A new option of the function must also reach its typed copies."""
    stub = (_PACKAGE / "forecast" / "__init__.pyi").read_text("utf-8")
    copies = [x for x in ast.parse(stub).body if isinstance(x, ast.FunctionDef)]
    assert copies
    for copy in copies:
        real = inspect.signature(getattr(forecast, copy.name)).parameters
        stated = [x.arg for x in [*copy.args.args, *copy.args.kwonlyargs]]
        assert stated == list(real)
        for option, default in zip(copy.args.kwonlyargs, copy.args.kw_defaults):
            assert ast.literal_eval(default) == real[option.arg].default


def _matches(value: object, stated: typing.Any) -> bool:
    """Compares a value with a type, looking inside tuples, lists and dicts."""
    if stated is typing.Any:
        return True
    if isinstance(stated, str):
        # The generic form of a Series only exists for type checkers.
        return isinstance(value, pd.Series)
    origin, inner = typing.get_origin(stated), typing.get_args(stated)
    if origin in (types.UnionType, typing.Union):
        return any(_matches(value, option) for option in inner)
    if not isinstance(value, origin or stated):
        return False
    if isinstance(value, dict):
        pairs = [part for pair in value.items() for part in pair]
        return all(map(_matches, pairs, inner * len(value)))
    if origin is tuple and Ellipsis not in inner:
        return len(value) == len(inner) and all(map(_matches, value, inner))
    if origin in (tuple, list):
        return all(_matches(item, inner[0]) for item in value)
    return True


@pytest.mark.parametrize(
    "scenario", typed_user.SCENARIOS, ids=lambda scenario: scenario.__name__
)
def test_types_match_real_values(scenario, tmp_path, monkeypatch):
    """Every type stated for a checker also holds in a real run."""
    checked = []

    def check(value, stated):
        checked.append(stated)
        assert _matches(value, stated), f"{type(value)} is not {stated}"
        return value

    monkeypatch.setattr(typed_user, "assert_type", check)
    scenario(tmp_path)
    assert checked
