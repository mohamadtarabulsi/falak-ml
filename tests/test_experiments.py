# SPDX-License-Identifier: SUL-1.0
"""Exercises experiment files using real fits on synthetic observations."""

import dataclasses
import datetime
import hashlib
import json
import os
import pathlib

import pytest

from falak_ml import dataset
from falak_ml import experiments
from falak_ml import schema


@pytest.fixture(name="data")
def _observations() -> dataset.Dataset:
    root = pathlib.Path(__file__).resolve().parents[1]
    return dataset.read_csv(
        root / "examples" / "observations.csv", features=("signal", "activity")
    )


def test_record_and_replay(tmp_path, data):
    """The first held-out week starts after one purged training label."""
    evaluation, path = experiments.run(tmp_path / "runs", data)
    report = experiments.read(path)
    assert path.name == report["run_id"] + ".json"
    assert report["config"]["features"] == ["signal", "activity"]
    assert report["config"]["target"] == "target"
    assert report["dependencies"]["scikit-learn"] != "uninstalled"
    assert report["dataset"]["rows"] == 84
    assert len(report["folds"]) == 8
    assert report["predictions"] == 56
    first = report["folds"][0]
    assert first["train_rows"] == 27
    assert first["purged_rows"] == 1
    assert first["test_rows"] == 7
    assert first["embargoed_rows"] == 0
    losses = [
        (row.prediction - data.y[row.row]) ** 2
        for row in evaluation.predictions
    ]
    assert first["score"] == pytest.approx(sum(losses[:7]) / 7)
    assert report["score"] == pytest.approx(sum(losses) / 56)
    assert experiments.verify(path, data) == evaluation
    text = path.read_text(encoding="utf-8")
    assert "observations.csv" not in text
    assert data.decision_times[0].isoformat() not in text
    assert str(evaluation.predictions[0].prediction) not in text


def test_unique_records_and_refusal_to_replace(tmp_path, data):
    """Identical runs retain separate IDs even when predictions agree."""
    _, first = experiments.run(tmp_path, data, filename="first.json")
    _, second = experiments.run(tmp_path, data)
    diff = experiments.compare(first, second)
    assert first == tmp_path / "first.json"
    assert diff["first_run"] != diff["second_run"]
    assert diff["same_predictions"]
    assert diff["score_delta"] == 0
    before = first.read_bytes()
    if os.name == "posix":
        assert not first.stat().st_mode & 0o222
    with pytest.raises(FileExistsError):
        experiments.run(tmp_path, data, filename="first.json")
    assert first.read_bytes() == before
    with pytest.raises(ValueError, match="filename"):
        experiments.run(tmp_path, data, filename="../escape.json")


def test_failed_evaluation_leaves_no_record(tmp_path, data):
    """A failure to produce validation folds cannot leave a partial run."""
    with pytest.raises(ValueError, match="No usable folds"):
        experiments.run(tmp_path, data, train_days=100)
    assert not list(tmp_path.iterdir())


def test_regression_comparison(tmp_path, data):
    """Only matched data, splits and metrics permit a score difference."""
    data = dataclasses.replace(data, y=data.x[:, 0] * 0.75 + 2)
    config = dict(task="regression", train_days=70, test_days=14)
    linear, first = experiments.run(tmp_path, data, **config)
    forest, second = experiments.run(tmp_path, data, kind="forest", **config)
    assert experiments.verify(second, data) == forest
    diff = experiments.compare(first, second)
    assert diff["comparable"] and diff["same_dependencies"]
    assert diff["config_changes"] == {"kind": ["linear", "forest"]}
    assert diff["first_metric"] == "Mean absolute error"
    assert diff["score_delta"] == forest.score - linear.score
    _, third = experiments.run(tmp_path, data, embargo_days=3, **config)
    diff = experiments.compare(first, third)
    assert not diff["same_splits"]
    assert diff["score_delta"] is None


def test_changed_data_or_task(tmp_path, data):
    """A single edited cell or a different task invalidates a comparison."""
    _, first = experiments.run(tmp_path, data)
    _, other = experiments.run(tmp_path, data, task="regression")
    assert experiments.compare(first, other)["score_delta"] is None
    changed = dataclasses.replace(data, x=data.x.copy())
    changed.x[0, 0] += 0.001
    _, second = experiments.run(tmp_path, changed)
    diff = experiments.compare(first, second)
    assert diff["same_splits"] and not diff["same_dataset"]
    assert diff["score_delta"] is None
    with pytest.raises(ValueError, match="dataset"):
        experiments.verify(first, changed)


def test_schema_and_feature_timestamps(tmp_path, data):
    """Both the provenance and each publication instant affect replay."""
    spec = schema.FeatureSchema(
        tuple(
            schema.Feature(name, "private-source", "v1", "ratio")
            for name in data.features
        )
    )
    published = tuple((at, at) for at in data.available_at)
    data = dataclasses.replace(data, schema=spec, feature_times=published)
    result, path = experiments.run(tmp_path, data)
    assert experiments.verify(path, data) == result
    assert "private-source" not in path.read_text(encoding="utf-8")
    revised = dataclasses.replace(spec.features[0], version="v2")
    updated = schema.FeatureSchema((revised, spec.features[1]))
    earlier = data.available_at[0] - datetime.timedelta(seconds=1)
    times = ((earlier, data.available_at[0]), *published[1:])
    for variant in (
        dataclasses.replace(data, schema=updated),
        dataclasses.replace(data, feature_times=times),
    ):
        with pytest.raises(ValueError, match="schema"):
            experiments.verify(path, variant)


@pytest.mark.parametrize("text", ["[]", "{}", "{", '{"sha256":"wrong"}'])
def test_malformed_record(tmp_path, text):
    """Invalid or edited JSON must fail before any attempt to replay."""
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        experiments.read(path)


def _sign(report, path):
    """Write an edited record with a checksum that matches its contents."""
    report.pop("sha256")
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"))
    report["sha256"] = hashlib.sha256(payload.encode("ascii")).hexdigest()
    path.write_text(json.dumps(report), encoding="utf-8")


def test_replay_checks_beyond_checksum(tmp_path, data):
    """A consistent checksum cannot establish that the results reproduce."""
    _, original = experiments.run(tmp_path, data)
    changed = tmp_path / "changed.json"
    for field, value, reason in (
        ("dependencies", {"python": "0.0"}, "dependency"),
        ("model", [], "parameters"),
        ("predictions_sha256", "a" * 64, "predictions_sha256"),
    ):
        report = experiments.read(original)
        report[field] = value
        _sign(report, changed)
        with pytest.raises(ValueError, match=reason):
            experiments.verify(changed, data)


@pytest.mark.parametrize(
    "path, value, reason",
    [
        (["format"], 3, "format or configuration"),
        (["format"], True, "format or configuration"),
        (["metric"], "Mean absolute error", "format or configuration"),
        (["config", "extra"], 1, "format or configuration"),
        (["config", "features"], ["signal", "signal"], "configuration"),
        (["config", "features"], ["signal", ""], "configuration"),
        (["config", "features"], [], "configuration"),
        (["config", "target"], "signal", "configuration"),
        (["config", "target"], "", "configuration"),
        (["config", "kind"], "boosted", "configuration"),
        (["config", "train_days"], 0, "configuration"),
        (["config", "test_days"], True, "configuration"),
        (["config", "embargo_days"], -1, "configuration"),
        (["config", "task"], "ranking", "Malformed"),
        (["run_id"], 1, "summary"),
        (["model"], {}, "summary"),
        (["dataset", "sha256"], "A" * 64, "summary"),
        (["predictions_sha256"], "0" * 63, "summary"),
        (["reference_predictions_sha256"], None, "summary"),
        (["folds"], [], "summary"),
        (["folds", 0, "indices_sha256"], "", "summary"),
        (["folds", 0, "purged_rows"], -1, "summary"),
        (["folds", 0, "train_rows"], 0, "summary"),
        (["folds", 0, "test_rows"], 8, "summary"),
        (["folds", 1, "fold"], 0, "summary"),
        (["dataset", "rows"], 56, "summary"),
        (["score"], 1.5, "Invalid score"),
        (["folds", 0, "reference_score"], -0.1, "Invalid reference_score"),
        (["score"], 0.5, "Inconsistent pooled score"),
    ],
)
def test_inconsistent_fields(tmp_path, data, path, value, reason):
    """A signed record still has to agree with itself in every field."""
    _, original = experiments.run(tmp_path, data)
    report = experiments.read(original)
    *parents, last = path
    owner = report
    for key in parents:
        owner = owner[key]
    owner[last] = value
    _sign(report, tmp_path / "changed.json")
    with pytest.raises(ValueError, match=reason):
        experiments.read(tmp_path / "changed.json")


def test_duplicate_json_key(tmp_path, data):
    """A parser that kept only the last value would see a valid checksum."""
    _, original = experiments.run(tmp_path, data)
    changed = tmp_path / "duplicate.json"
    text = original.read_text(encoding="utf-8")
    changed.write_text('{"score":999,' + text[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate key"):
        experiments.read(changed)


def test_timestamp_and_array_layout(tmp_path, data):
    """Equivalent representations agree, but one microsecond matters."""
    _, path = experiments.run(tmp_path, data)
    zone = datetime.timezone(datetime.timedelta(hours=3))
    equivalent = dataclasses.replace(
        data,
        decision_times=tuple(
            time.astimezone(zone) for time in data.decision_times
        ),
        x=data.x.copy(order="F"),
    )
    experiments.verify(path, equivalent)
    earlier = data.available_at[0] - datetime.timedelta(microseconds=1)
    changed = dataclasses.replace(
        data, available_at=(earlier, *data.available_at[1:])
    )
    with pytest.raises(ValueError, match="dataset"):
        experiments.verify(path, changed)


def test_equivalent_schema_bounds_replay(tmp_path, data):
    """Equivalent integer, decimal and signed zero bounds share a digest."""
    first = schema.Feature("signal", "station", "v1", "ratio")
    second = schema.Feature("activity", "station", "v1", "count", 0, 100)
    published = tuple((at, at) for at in data.available_at)
    data = dataclasses.replace(
        data,
        schema=schema.FeatureSchema((first, second)),
        feature_times=published,
    )
    result, path = experiments.run(tmp_path, data)
    same = dataclasses.replace(second, minimum=-0.0, maximum=100.0)
    equivalent = schema.FeatureSchema((first, same))
    assert (
        experiments.verify(path, dataclasses.replace(data, schema=equivalent))
        == result
    )
    wider = dataclasses.replace(second, maximum=101)
    changed = schema.FeatureSchema((first, wider))
    with pytest.raises(ValueError, match="schema"):
        experiments.verify(path, dataclasses.replace(data, schema=changed))
