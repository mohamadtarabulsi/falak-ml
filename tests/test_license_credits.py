# SPDX-License-Identifier: SUL-1.0
"""Checks the credits for code that Falak adapted from other projects."""

from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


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
