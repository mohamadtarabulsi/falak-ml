# SPDX-License-Identifier: SUL-1.0
"""Checks that dates and lengths of time name their unit.

NumPy 2.5 warns about a time without a unit, and pandas 2 passes one on for
`pd.Timedelta(days=1)` and `pd.Timedelta("1D")`. `pd.Timedelta(1, "D")` works
with every version.
"""

import ast
from pathlib import Path
import re

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_FENCE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _unitless(call):
    """Says whether a call makes a time from words or without a unit."""
    name = getattr(call.func, "attr", None)
    words = bool(call.args) and isinstance(call.args[0], ast.Constant)
    words = words and isinstance(call.args[0].value, str)
    if name == "Timedelta":
        named = {word.arg for word in call.keywords} - {"unit"}
        return bool(named) or (words and call.args[0].value != "NaT")
    alone = len(call.args) == 1 and not call.keywords
    if name == "datetime64":
        return alone and words and call.args[0].value == "NaT"
    return name == "timedelta64" and alone


def _findings(source):
    calls = (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call))
    return [ast.unparse(call) for call in calls if _unitless(call)]


@pytest.mark.parametrize(
    "source, unitless",
    [
        ("pd.Timedelta(days=1)", True),
        ("pd.Timedelta('1D')", True),
        ("np.datetime64('NaT')", True),
        ("np.timedelta64(1)", True),
        ("pd.Timedelta(1, 'D')", False),
        ("pd.Timedelta(1, unit='h')", False),
        ("pd.Timedelta(holding)", False),
        ("pd.DateOffset(days=1)", False),
        ("np.datetime64('NaT', 'ns')", False),
        ("np.datetime64('2024-01-01')", False),
    ],
)
def test_the_check_knows_which_forms_have_a_unit(source, unitless):
    assert bool(_findings(source)) == unitless


def test_every_time_in_the_package_and_guides_has_a_unit():
    folders = ("src/falak_ml", "tests", "tools", "benchmarks", "examples")
    sources = [
        (path, path.read_text(encoding="utf-8"))
        for folder in folders
        for path in (_ROOT / folder).rglob("*.py")
    ]
    for path in (_ROOT / "docs").rglob("*.md"):
        blocks = _FENCE.findall(path.read_text(encoding="utf-8"))
        sources += [(path, block) for block in blocks]
    assert len(sources) > 300
    found = [(str(path), _findings(source)) for path, source in sources]
    assert not [item for item in found if item[1]]
