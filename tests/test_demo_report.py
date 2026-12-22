# SPDX-License-Identifier: SUL-1.0
"""Regression checks for metrics from the planted leak demonstration."""

import json
import pathlib
import subprocess
import sys


def test_leaked_predictions_cannot_qualify(tmp_path: pathlib.Path) -> None:
    """Checks the original outcomes, unequal fold sizes and canary veto.

    Args:
        tmp_path: Temporary parent directory for the demonstration run.
    """
    root = pathlib.Path(__file__).resolve().parents[1]
    run = tmp_path / "demo"
    subprocess.run(
        [sys.executable, "examples/planted_leak_demo.py", "--output", str(run)],
        cwd=root,
        check=True,
    )
    path = run / "walk_forward_report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    calibration = report["walkforward_calibration_report"]
    assert calibration["meets_done"] is True
    assert calibration["n_folds"] == 4
    # Positive four-day returns in the seeded research sample, before shuffling.
    counts = [(27, 51), (18, 51), (29, 51), (38, 52)]
    pairs = zip(calibration["folds"], counts, strict=True)
    for number, (fold, (positive, size)) in enumerate(pairs, start=1):
        assert fold["fold"] == number
        assert fold["n_test"] == size
        assert fold["event_rate"] == positive / size
        assert fold["mean_probability"] == fold["event_rate"]
        assert fold["brier"] == 0.0
    assert report["oos_base_rate_aggregated"] == 112 / 205
    assert report["oos_brier_aggregated"] == 0.0
    assert report["oos_hit_rate_aggregated"] == 1.0
    selection = report["validation"]
    assert selection["n_trials"] == 1
    assert selection["n_scored_folds"] == 4
    assert selection["selection_eligible"] is False
    assert "shuffled labels" in selection["selection_reason"]
    card = (run / "card.md").read_text(encoding="utf-8")
    tables, missing = card.split("## Not recorded in this run")
    assert "| Brier score | 0.0 |" in tables
    assert "| Hit rate | 1.0 |" in tables
    assert "| Eligible for selection | false |" in tables
    assert selection["selection_reason"] in tables
    for number, (_, size) in enumerate(counts, start=1):
        assert f"| {number} | {size} |" in tables
    assert "Net portfolio simulation" not in tables
    assert "- Net portfolio simulation" in missing
    assert "- Reserved window outcomes" in missing
