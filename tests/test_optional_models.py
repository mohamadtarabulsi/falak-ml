# SPDX-License-Identifier: SUL-1.0
"""Exercises optional model integrations and their missing dependency errors."""

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("model", ("xgboost", "lightgbm", "torch"))
def test_optional_model(model: str, tmp_path: pathlib.Path) -> None:
    """Checks real CPU fits when installed and actionable errors otherwise."""
    command = [
        sys.executable,
        "-Werror",
        str(_EXAMPLES / "train_optional.py"),
        "--model",
        model,
    ]
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    if importlib.util.find_spec(model) is None:
        assert result.returncode == 2
        assert f"No module named '{model}'" in result.stderr
        assert "docs/optional-models.md" in result.stderr
        return

    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert record["model"] == model
    assert record["folds"] == 8
    assert record["test_rows"] == 56
    assert record["reference_brier"] == pytest.approx(0.2640808154378724)
    assert 0 < record["brier"] < 1
    first, second = record.pop("forecasts")
    assert record["last_label_end"] < first["decision_time"]
    assert first["decision_time"] < second["decision_time"]
    assert 0 <= first["probability"] <= 1
    assert 0 <= second["probability"] <= 1
    assert first["probability"] != second["probability"]

    # Supplying only a history must never score the bundled future rows.
    repeated = subprocess.run(
        [*command, "--history", str(_EXAMPLES / "observations.csv")],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(repeated.stdout) == {**record, "forecasts": []}
