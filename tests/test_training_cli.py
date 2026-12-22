# SPDX-License-Identifier: SUL-1.0
"""Exercise CSV training and inference in independent Python processes."""

import csv
import io
import pathlib
import statistics
import subprocess
import sys

import joblib
import pytest

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
_DATA = _EXAMPLES / "observations.csv"
_CLI = ("-m", "falak_ml")


def _run(*args: str | pathlib.Path, fails: bool = False) -> str:
    """Runs the CLI or an example and returns the expected output stream."""
    result = subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if fails:
        assert result.returncode != 0
        assert result.stderr.strip()
        assert "Traceback" not in result.stderr
        return result.stderr
    assert result.returncode == 0, result.stderr
    return result.stdout


def _rows(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_held_out_predictions(tmp_path: pathlib.Path) -> None:
    """Recompute the reported Brier score from the original targets.

    Args:
        tmp_path: Isolated destination for the held-out predictions.
    """
    path = tmp_path / "predictions.csv"
    report = _run(*_CLI, "train", _DATA, "--predictions", path)
    assert "8 folds, 56 held-out predictions" in report
    data = _rows(_DATA)
    rows = _rows(path)
    assert list(rows[0]) == ["fold", "row", "decision_time", "actual", "p_1"]
    assert [int(row["row"]) for row in rows] == list(range(28, 84))
    losses = []
    for index, row in enumerate(rows):
        observation = data[index + 28]
        assert int(row["fold"]) == index // 7
        assert row["decision_time"] == observation["decision_time"]
        target = float(observation["target"])
        assert float(row["actual"]) == target
        probability = float(row["p_1"])
        assert 0 <= probability <= 1
        losses.append((probability - target) ** 2)
    assert f"Brier score {statistics.fmean(losses):.4f}" in report


def test_featured_forest_regression(tmp_path: pathlib.Path) -> None:
    """Fit a regression forest after the feature warmup.

    Args:
        tmp_path: Directory for the expanded CSV and predictions.
    """
    featured = tmp_path / "featured.csv"
    path = tmp_path / "predictions.csv"
    _run(_EXAMPLES / "add_feature.py", _DATA, featured)
    rows = _rows(featured)
    data = _rows(_DATA)
    assert len(rows) == len(data) - 3
    prior = statistics.fmean(float(row["signal"]) for row in data[:3])
    gap = float(data[3]["signal"]) - prior
    assert float(rows[0]["signal_gap"]) == pytest.approx(gap)
    report = _run(
        *_CLI,
        "train",
        featured,
        "--features",
        "signal",
        "activity",
        "signal_gap",
        "--target",
        "target",
        "--task",
        "regression",
        "--model",
        "forest",
        "--predictions",
        path,
    )
    assert "53 held-out predictions" in report
    predictions = _rows(path)
    assert len(predictions) == 53
    errors = []
    for actual, prediction in zip(rows[28:], predictions, strict=True):
        target = float(actual["target"])
        assert float(prediction["actual"]) == target
        errors.append(abs(target - float(prediction["prediction"])))
    assert f"Mean absolute error {statistics.fmean(errors):.4f}" in report


def test_predict_from_saved_model(tmp_path: pathlib.Path) -> None:
    """Check reuse of a model on unlabeled rows and its time boundary.

    Args:
        tmp_path: Directory for the model and prediction inputs and outputs.
    """
    model = tmp_path / "model.joblib"
    inputs = tmp_path / "inputs.csv"
    output = tmp_path / "results.csv"
    _run(*_CLI, "train", _DATA, "--save-model", model)
    predict = (*_CLI, "predict", inputs, "--trusted-model", model)
    header = "decision_time,available_at,signal,activity\n"
    inputs.write_text(
        header + "2025-03-27T09:00:00Z,2025-03-27T08:59:00Z,0.2,44\n",
        encoding="utf-8",
    )
    rows = list(csv.DictReader(io.StringIO(_run(*predict))))
    assert len(rows) == 1
    assert list(rows[0]) == ["row", "decision_time", "p_1"]
    assert 0 <= float(rows[0]["p_1"]) <= 1
    _run(*predict, "--output", output)
    assert _rows(output) == rows

    # The last training outcome resolves exactly at this decision time.
    inputs.write_text(
        header + "2025-03-26T09:00:00Z,2025-03-26T08:59:00Z,0.2,44\n",
        encoding="utf-8",
    )
    refused = tmp_path / "refused.csv"
    error = _run(*predict, "--output", refused, fails=True)
    assert "after" in error.lower()
    assert not refused.exists()


@pytest.mark.parametrize("existing", ["predictions.csv", "model.joblib"])
def test_protect_existing_results(
    tmp_path: pathlib.Path, existing: str
) -> None:
    """Leave both destinations untouched when either already exists.

    Args:
        tmp_path: Directory for both outputs of the training command.
        existing: Name of the artifact belonging to a previous run.
    """
    protected = tmp_path / existing
    protected.write_bytes(b"previous result")
    error = _run(
        *_CLI,
        "train",
        _DATA,
        "--predictions",
        tmp_path / "predictions.csv",
        "--save-model",
        tmp_path / "model.joblib",
        fails=True,
    )
    assert existing in error
    assert protected.read_bytes() == b"previous result"
    assert list(tmp_path.iterdir()) == [protected]


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (True, "Could not load model"),
        (False, "Expected a falak-ml model"),
    ],
)
def test_invalid_saved_model(
    tmp_path: pathlib.Path, corrupt: bool, message: str
) -> None:
    """Reject unreadable artifacts and joblib files of the wrong type.

    Args:
        tmp_path: Directory for the invalid model and prediction request.
        corrupt: Whether to truncate the serialized object.
        message: Diagnostic that distinguishes the two failure modes.
    """
    model = tmp_path / "invalid.joblib"
    inputs = tmp_path / "inputs.csv"
    output = tmp_path / "predictions.csv"
    joblib.dump({"features": ["signal", "activity"]}, model)
    if corrupt:
        model.write_bytes(model.read_bytes()[:2])
    inputs.write_text(
        "decision_time,available_at,signal,activity\n"
        "2025-03-27T09:00:00Z,2025-03-27T08:59:00Z,0.2,44\n",
        encoding="utf-8",
    )
    error = _run(
        *_CLI,
        "predict",
        inputs,
        "--trusted-model",
        model,
        "--output",
        output,
        fails=True,
    )
    assert message in error
    assert model.name in error
    assert not output.exists()


def _write_load_data(path: pathlib.Path) -> list[float]:
    """Builds a continuous target with a known dependence on both features."""
    loads = []
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        times = ("decision_time", "available_at", "label_end")
        writer.writerow((*times, "temperature", "humidity", "load"))
        for row in _rows(_DATA):
            temperature = float(row["signal"])
            humidity = float(row["activity"])
            load = 8.5 + 1.25 * temperature + 0.1 * humidity
            loads.append(load)
            timestamps = [row[name] for name in times]
            writer.writerow((*timestamps, temperature, humidity, load))
    return loads


def test_custom_regression_schema(tmp_path: pathlib.Path) -> None:
    """Reuse named features in a different column order at prediction time.

    Args:
        tmp_path: Directory for training data, predictions and fitted model.
    """
    data = tmp_path / "load.csv"
    model = tmp_path / "load.joblib"
    predictions = tmp_path / "held_out.csv"
    loads = _write_load_data(data)
    report = _run(
        *_CLI,
        "train",
        data,
        "--features",
        "temperature",
        "humidity",
        "--target",
        "load",
        "--task",
        "regression",
        "--predictions",
        predictions,
        "--save-model",
        model,
    )
    rows = _rows(predictions)
    assert [float(row["actual"]) for row in rows] == pytest.approx(loads[28:])
    errors = [
        abs(float(row["prediction"]) - load)
        for row, load in zip(rows, loads[28:], strict=True)
    ]
    assert statistics.fmean(errors) < 0.2
    assert f"Mean absolute error {statistics.fmean(errors):.4f}" in report

    future = tmp_path / "future.csv"
    future.write_text(
        "decision_time,available_at,humidity,temperature\n"
        "2025-03-27T09:00:00Z,2025-03-27T08:59:00Z,60,0.2\n"
        "2025-03-28T09:00:00Z,2025-03-28T08:59:00Z,90,1.0\n",
        encoding="utf-8",
    )
    result = _run(*_CLI, "predict", future, "--trusted-model", model)
    forecasts = list(csv.DictReader(io.StringIO(result)))
    assert list(forecasts[0]) == ["row", "decision_time", "prediction"]
    # Ridge regularization slightly shrinks the fitted coefficients.
    values = [float(row["prediction"]) for row in forecasts]
    assert values == pytest.approx([14.75, 18.75], abs=0.1)
