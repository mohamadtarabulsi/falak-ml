# SPDX-License-Identifier: SUL-1.0
"""Checks the credits for code that Falak adapted from other projects."""

import importlib.util
from pathlib import Path

import pytest

# pylint: disable=protected-access

_ROOT = Path(__file__).resolve().parents[1]
_SPDX = "# SPDX-License-Identifier: SUL-1.0"
_DARTS = "# Adapted from Darts. Copyright 2019 Unit8 SA. Changes: smaller."
_GLUON = "# Adapted from AutoGluon, Copyright 2019 Amazon.com, Inc. Modified."
_OTHER = (
    "# Adapted from other. Copyright 2009-2026 The Others. Changes: smaller."
)


@pytest.fixture(name="tool", scope="module")
def _tool():
    """Loads the check that runs on every built wheel."""
    path = _ROOT / "tools" / "check_distribution.py"
    spec = importlib.util.spec_from_file_location("check_distribution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("module", "section", "required"),
    [
        (
            "toto1",
            "Datadog Toto 1",
            "```\nDatadog Toto\nCopyright [2005-Present] Datadog, Inc.\nThis "
            "product includes software developed at Datadog "
            "(https://www.datadoghq.com/).\n```",
        ),
        (
            "patchtstfm",
            "IBM Granite TSFM",
            "Copyright contributors to the TSFM project",
        ),
        ("density_ratio", "MLForecast", "`estimate_density_ratio`"),
        ("_transfer_intervals", "MLForecast", "`_compute_series_scales`"),
    ],
)
def test_rewritten_code_names_its_source(module, section, required):
    """Code that follows a reference step by step needs its full credit."""
    path = f"src/falak_ml/forecast/{module}.py"
    lines = (_ROOT / path).read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith("SUL-1.0 AND Apache-2.0")
    assert lines[1].startswith("# Adapted from ") and section in lines[1]
    notices = (_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    (text,) = [
        part for part in notices.split("\n## ") if part.startswith(section)
    ]
    assert f"`{path}` adapts" in text
    assert required in text


def test_every_credit_is_complete(tool):
    """The headers and the notices of the source tree pass the check."""
    adapted = set()
    for path in sorted((_ROOT / "src").rglob("*.py")):
        name = path.relative_to(_ROOT).as_posix()
        if tool._check_credit(name, path.read_text(encoding="utf-8")):
            adapted.add(name)
    assert "src/falak_ml/forecast/cqr.py" in adapted
    notices = (_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    tool._check_notices(adapted, notices)
    with pytest.raises(ValueError, match="missing .*cqr.py"):
        tool._check_notices(adapted, notices.replace("forecast/cqr.py", "x"))


@pytest.mark.parametrize(
    ("header", "credited"),
    [
        (_SPDX, False),
        (f"{_SPDX} AND Apache-2.0\n{_DARTS}", True),
        (f"{_SPDX} AND Apache-2.0\n{_GLUON}", True),
        (
            f"{_SPDX} AND Apache-2.0\n# Adapted from AutoGluon and GluonTS,\n"
            "# Copyright 2018-2019 Amazon.com, Inc. Changes: smaller.",
            True,
        ),
        (
            f"{_SPDX} AND Apache-2.0 AND MIT\n# Adapted from Darts,\n"
            "# Copyright 2019 Unit8 SA. Copyright 2020\n# Phil Wang (MIT). "
            "Changes: smaller.",
            True,
        ),
        (f"{_SPDX} AND MIT\n{_OTHER}", True),
        (f"{_SPDX} AND BSD-3-Clause\n{_OTHER} Names follow Darts.", True),
        (f"{_SPDX} AND Apache-2.0 AND BSD-3-Clause\n{_DARTS}\n{_OTHER}", True),
        (f"{_SPDX}\nimport abc\n\n# The MIT data set.", False),
    ],
)
def test_complete_headers_pass(tool, header, credited):
    assert tool._check_credit("module.py", f"{header}\n") is credited


@pytest.mark.parametrize(
    ("header", "message"),
    [
        (f"{_SPDX}\nimport abc\n\n{_DARTS}", "expected .*Apache-2.0'"),
        (f"{_SPDX} AND Apache-2.0", "expected .*SUL-1.0'"),
        (f"{_SPDX} AND Apache-2.0 AND MIT\n{_DARTS}", "expected .*2.0'"),
        (f"{_SPDX} AND Apache-2.0\n{_DARTS} (MIT)", "wrong license"),
        (
            f"{_SPDX} AND Apache-2.0\n# Adapted from Darts. Copyright 2020 "
            "Phil Wang. Modified.",
            "AND MIT'",
        ),
        (f"{_SPDX}\n{_OTHER}", "license of each source"),
        (f"{_SPDX} AND GPL-3.0-only\n{_OTHER}", "Falak accepts Apache-2.0"),
        (f"{_SPDX} AND BSD-3-Clause\n{_DARTS}\n{_OTHER}", "each source"),
        (
            f"{_SPDX} AND Apache-2.0\n# Adapted from Darts. Unchanged.",
            "add 'Changes",
        ),
        (
            f"{_SPDX} AND Apache-2.0\n# Adapted from autogluon, "
            "Copyright 2018-2019 Amazon.com, Inc. Modified.",
            "Copyright 2019 Amazon",
        ),
        (
            f"{_SPDX} AND Apache-2.0\n# Adapted from AutoGluon and GluonTS, "
            "Copyright 2019 Amazon.com, Inc. Modified.",
            "2018-2019",
        ),
        ("import abc", "expected .*SUL-1.0'"),
    ],
)
def test_incomplete_headers_fail(tool, header, message):
    with pytest.raises(ValueError, match=f"module.py: .*{message}"):
        tool._check_credit("module.py", f"{header}\n")
