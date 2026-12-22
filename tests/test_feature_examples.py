# SPDX-License-Identifier: SUL-1.0
"""Checks feature examples and restrictions on outcome columns."""

import pathlib
import subprocess
import sys

import pytest

from falak_ml import features
from tests import feature_data


def test_signal_gap_example(tmp_path):
    """The CLI subtracts the previous three values within each series."""
    path = tmp_path / "input.csv"
    output = tmp_path / "out.csv"
    feature_data.write(
        path,
        [
            ("09:00Z", "08:00Z", "A", 1),
            ("10:00Z", "09:00Z", "A", 2),
            ("10:00Z", "09:00Z", "B", 500),
            ("11:00Z", "10:00Z", "A", 3),
            ("12:00Z", "11:00Z", "A", 10),
        ],
    )
    script = pathlib.Path(__file__).parents[1] / "examples" / "add_feature.py"
    subprocess.run(
        [sys.executable, script, path, output, "--group-by", "series"],
        check=True,
    )
    assert [float(row["signal_gap"]) for row in feature_data.read(output)] == [
        8.0
    ]


@pytest.mark.parametrize("role", ["column", "group_by"])
@pytest.mark.parametrize(
    "field,options",
    [
        ("target", {}),
        ("outcome", {"target": "outcome"}),
        ("label_end", {}),
        ("label_end", {"target": "outcome"}),
        ("label_end", {"target": None}),
    ],
)
def test_outcomes_cannot_define_values_or_groups(
    tmp_path, role, field, options
):
    """Group membership can leak a label even when the input is safe."""
    path = tmp_path / "source.csv"
    path.write_text(
        "decision_time,available_at,signal,target,outcome,label_end\n"
        "2025-02-01T09:00Z,2025-02-01T08:00Z,2,1,0,2025-02-01T10:00Z\n",
        encoding="utf-8",
    )
    settings = {"column": "signal", role: field, **options}
    output = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="target or label_end"):
        features.add_rolling_feature(
            path, output, name="total", window=1, transform=sum, **settings
        )
    assert not output.exists()


def test_unlabeled_inputs_can_use_a_field_named_target(tmp_path):
    """An explicit unlabeled schema permits a known input named target."""
    path = tmp_path / "plans.csv"
    path.write_text(
        "decision_time,available_at,target\n"
        "2025-02-01T09:00Z,2025-02-01T08:00Z,30\n",
        encoding="utf-8",
    )
    output = tmp_path / "out.csv"
    features.add_rolling_feature(
        path,
        output,
        name="plan",
        column="target",
        window=1,
        transform=sum,
        target=None,
    )
    assert feature_data.read(output)[0]["plan"] == "30.0"


def test_signal_gap_continues_from_labeled_history(tmp_path):
    """The future CSV receives both gaps without any labels or past rows."""
    examples = pathlib.Path(__file__).parents[1] / "examples"
    history = examples / "observations.csv"
    future = examples / "future.csv"
    output = tmp_path / "out.csv"
    subprocess.run(
        [
            sys.executable,
            examples / "add_feature.py",
            future,
            output,
            "--history",
            history,
        ],
        check=True,
    )
    rows = feature_data.read(output)
    expected = feature_data.read(future)
    assert len(rows) == len(expected) == 2
    previous = [float(row["signal"]) for row in feature_data.read(history)[-3:]]
    for actual, raw in zip(rows, expected, strict=True):
        assert list(actual) == [*raw, "signal_gap"]
        assert actual["decision_time"] == raw["decision_time"]
        current = float(raw["signal"])
        assert float(actual["signal_gap"]) == pytest.approx(
            current - sum(previous[-3:]) / 3
        )
        previous.append(current)
