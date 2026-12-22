# SPDX-License-Identifier: SUL-1.0
"""Check training baselines against direct slices of the example history."""

import dataclasses
import datetime
import hashlib
import json
import pathlib
import statistics

import numpy as np
import pytest

from falak_ml import dataset
from falak_ml import experiments
from falak_ml import training


@pytest.fixture(name="data")
def _observations() -> dataset.Dataset:
    source = pathlib.Path(__file__).resolve().parents[1] / "examples"
    return dataset.read_csv(
        source / "observations.csv", features=("signal", "activity")
    )


@pytest.mark.parametrize("task", ["binary", "regression"])
@pytest.mark.parametrize("gap", [0, 2])
def test_references(data, task, gap, tmp_path):
    """Exclude outcomes resolving on the cutoff and all gap decisions."""
    if task == "regression":
        data = dataclasses.replace(data, y=np.arange(84, dtype=float) ** 2)
    ends = list(data.label_ends)
    ends[1] = data.decision_times[28 + gap]
    data = dataclasses.replace(data, label_ends=tuple(ends))
    result, path = experiments.run(
        tmp_path, data, task=task, embargo_days=gap, test_days=9
    )
    report = experiments.read(path)
    assert report["format"] == 2
    losses = []
    for fold in report["folds"]:
        start = 28 + gap + fold["fold"] * 9
        history = [
            float(data.y[i])
            for i in range(start - gap)
            if ends[i] < data.decision_times[start]
        ]
        expected = (
            statistics.mean(history)
            if task == "binary"
            else statistics.median(history)
        )
        rows = [row for row in result.predictions if row.fold == fold["fold"]]
        assert all(row.reference == expected for row in rows)
        errors = [
            abs(row.actual - expected) ** (2 if task == "binary" else 1)
            for row in rows
        ]
        assert fold["reference_score"] == pytest.approx(statistics.mean(errors))
        losses.extend(errors)
    assert result.reference_score == pytest.approx(statistics.mean(losses))
    assert report["reference_score"] == result.reference_score
    assert experiments.verify(path, data) == result


def _rewrite(path, record):
    """Simulate a well-formed checksum around a logically invalid report."""
    record.pop("sha256")
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
    record["sha256"] = hashlib.sha256(payload.encode("ascii")).hexdigest()
    path.write_text(json.dumps(record), encoding="utf-8")


def test_invalid_score_and_count(data, tmp_path):
    """Checksums alone cannot establish the validity of summary statistics."""
    _, path = experiments.run(tmp_path, data)
    invalid = tmp_path / "invalid.json"
    for key, value in (
        ("score", True),
        ("score", 1.5),
        ("reference_score", 0),
        ("test_rows", -1),
        ("indices_sha256", "missing"),
        ("fold", 2),
    ):
        record = experiments.read(path)
        record["folds"][0][key] = value
        _rewrite(invalid, record)
        with pytest.raises(ValueError):
            experiments.read(invalid)


def test_pre_reference_record(data, tmp_path):
    """Existing records remain readable and comparable."""
    _, path = experiments.run(tmp_path, data)
    legacy = tmp_path / "legacy.json"
    report = experiments.read(path)
    report["format"] = 1
    del report["reference_predictions_sha256"]
    for item in (report, *report["folds"]):
        del item["reference_score"]
    _rewrite(legacy, report)
    assert experiments.compare(legacy, path)["score_delta"] == 0
    with pytest.raises(ValueError, match="original environment"):
        experiments.verify(legacy, data)


def test_no_reference():
    """Manual predictions keep their original semantics."""
    row = training.Prediction(0, 1, datetime.datetime.now(datetime.UTC), 0, 0.5)
    assert training.score([row], "binary") == 0.25
    with pytest.raises(ValueError, match="Missing"):
        training.score([row], "binary", reference=True)


def test_equal_losses_different_forecasts(data, tmp_path, monkeypatch):
    """Complementary forecasts tie on a balanced fold but differ on replay."""
    labels = np.zeros(84)
    labels[:79:4] = 1
    labels[-2:] = 1
    data = dataclasses.replace(data, y=labels)
    result, path = experiments.run(tmp_path, data, train_days=80)
    assert result.predictions[0].reference == 20 / 79
    altered = [
        dataclasses.replace(row, reference=59 / 79)
        for row in result.predictions
    ]
    assert (
        training.score(altered, "binary", reference=True)
        == result.reference_score
    )
    monkeypatch.setattr(training, "_constant", lambda *_: 59 / 79)
    with pytest.raises(ValueError, match="reference_predictions_sha256"):
        experiments.verify(path, data)
