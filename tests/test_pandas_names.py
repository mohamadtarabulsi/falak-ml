# SPDX-License-Identifier: SUL-1.0
"""Keeps code and guides free of names that pandas 3 changed or retires."""

import ast
from pathlib import Path
import re

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_FENCE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
_BETTER = {
    "dayofweek": "day_of_week",
    "dayofyear": "day_of_year",
    "infer_freq": "_frequencies.infer, which pandas 3 gives no warning for",
    "Tick": "_frequencies.FIXED, because a day is no Tick in pandas 3",
    "inplace": "the returned table",
}
# These two treat a day on its own.
_ALLOWED = {"_frequencies.py", "resampling.py"}


def _findings(source):
    """Lists what to write instead of the names that a source uses."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Call):
            names.update(word.arg for word in node.keywords)
    return [f"{name}: use {_BETTER[name]}" for name in names & set(_BETTER)]


@pytest.mark.parametrize(
    "source, found",
    [
        ("dates.dt.dayofweek", True),
        ("isinstance(rule, pd.offsets.Tick)", True),
        ("frame.sort_values('ds', inplace=True)", True),
        ("dates.dt.day_of_week", False),
        ("date.weekday()", False),
    ],
)
def test_the_check_knows_the_names(source, found):
    assert bool(_findings(source)) == found


def test_the_package_and_guides_use_names_that_both_versions_keep():
    folders = ("src/falak_ml", "tests", "tools", "benchmarks", "examples")
    sources = [
        (path, path.read_text(encoding="utf-8"))
        for folder in folders
        for path in (_ROOT / folder).rglob("*.py")
        if path.name not in _ALLOWED
    ]
    for path in (_ROOT / "docs").rglob("*.md"):
        blocks = _FENCE.findall(path.read_text(encoding="utf-8"))
        sources += [(path, block) for block in blocks]
    found = [(str(path), _findings(source)) for path, source in sources]
    assert not [item for item in found if item[1]]
