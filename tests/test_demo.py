# SPDX-License-Identifier: SUL-1.0
"""End-to-end checks for the standalone synthetic example."""

import json
import pathlib
import subprocess
import sys


def test_planted_leaks(tmp_path: pathlib.Path) -> None:
    """Each planted defect is detected and recorded in the rejected card.

    Args:
        tmp_path: Isolated directory for the claim store and model card.
    """
    root = pathlib.Path(__file__).resolve().parents[1]
    script = root / "examples" / "planted_leak_demo.py"
    run = tmp_path / "demo"
    result = subprocess.run(
        [sys.executable, str(script), "--output", str(run)],
        check=True,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    card = (run / "card.md").read_text(encoding="utf-8")
    record = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert record["overall_ok"] is False
    assert record["lockbox"]["look_count"] == 1
    assert "Reject the leaking predictor" in card
    for check in (
        "Availability guard",
        "Purge and embargo",
        "Shuffled-label canary",
        "Lockbox",
    ):
        assert f"{check} caught" in result.stdout
        assert record["steps"][check]["status"] == "caught"
        assert f"| {check} | Caught: " in card
    assert (
        "| Availability guard | Caught: tomorrow's return (0.01288) |" in card
    )
    assert "| Lockbox | Caught: reuse of 29 reserved dates |" in card
