# SPDX-License-Identifier: SUL-1.0
"""Keep documented public names available from the forecast namespace."""

import ast
from pathlib import Path

from falak_ml import forecast


def test_public_names_match_exports():
    """Every re-exported object can be imported by its documented name."""
    source = Path(forecast.__file__).read_text(encoding="utf-8")
    imports = [
        name.asname or name.name
        for statement in ast.parse(source).body
        if isinstance(statement, ast.ImportFrom)
        for name in statement.names
        if not (name.asname or name.name).startswith("_")
    ]
    assert sorted(imports) == sorted(set(imports)) == forecast.__all__
    for name in imports:
        assert getattr(forecast, name) is not None
