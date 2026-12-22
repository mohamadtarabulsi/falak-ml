# SPDX-License-Identifier: SUL-1.0
"""Exercise the command line with records, saved models and later batches."""

import csv
import json
import pathlib
import sys

import pytest

from falak_ml import __main__ as cli
from falak_ml import training

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
_HISTORY = _EXAMPLES / "observations.csv"
_FUTURE = _EXAMPLES / "future.csv"
_METADATA = {"source": "sensor", "version": "v1", "unit": "ratio"}


def _invoke(*args: object) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["falak-ml", *map(str, args)])
        cli.main()


def _write(
    source: pathlib.Path,
    dest: pathlib.Path,
    *,
    strict: bool = True,
    scale: int = 1,
    unit: str = "ratio",
) -> None:
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if strict:
            for key, value in _METADATA.items():
                row[f"signal__{key}"] = value
            row["signal__available_at"] = row["available_at"]
            row["signal__unit"] = unit
        row["signal"] = str(float(row["signal"]) * scale)
        if "target" in row:
            row["adjusted"] = row["target"]
    with dest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_record_replay_and_monitor(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same schema must follow a model through its whole lifecycle."""
    spec = tmp_path / "schema.json"
    feature = dict(name="signal", minimum=-5, maximum=5, **_METADATA)
    spec.write_text(json.dumps({"features": [feature]}), encoding="utf-8")
    model = tmp_path / "model.joblib"
    record = tmp_path / "run.json"
    predictions = tmp_path / "held_out.csv"
    history = tmp_path / "history.csv"
    future = tmp_path / "future.csv"
    _write(_HISTORY, history)
    _write(_FUTURE, future)
    _invoke(
        "train",
        history,
        "--schema",
        spec,
        "--save-model",
        model,
        "--predictions",
        predictions,
        "--record",
        record,
    )
    assert len(predictions.read_text(encoding="utf-8").splitlines()) == 57
    _invoke("verify", record, history, "--schema", spec)
    assert "Verified 56 predictions" in capsys.readouterr().out
    _invoke("compare", record, record)
    assert json.loads(capsys.readouterr().out)["same_predictions"]
    params = (future, "--trusted-model", model)
    _invoke("predict", *params)
    assert len(capsys.readouterr().out.splitlines()) == 3

    with pytest.raises(SystemExit) as exc:
        _invoke("monitor", *params)
    assert exc.value.code == 3
    assert json.loads(capsys.readouterr().out)["status"] == "insufficient_data"
    with pytest.raises(SystemExit) as exc:
        _invoke("monitor", *params, "--min-samples", 2, "--max-drift", 0)
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "alert"
    _invoke("monitor", *params, "--min-samples", 2, "--max-drift", 1)
    assert json.loads(capsys.readouterr().out)["status"] == "ok"

    for scale, unit in [(1, "percent"), (100, "ratio")]:
        _write(_FUTURE, future, scale=scale, unit=unit)
        for command in ("predict", "monitor"):
            with pytest.raises(SystemExit) as exc:
                _invoke(command, *params)
            assert exc.value.code == 2
            assert not capsys.readouterr().out


def test_leak_and_unit_change(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse both the renamed target and a later 100-fold scale change."""
    model = tmp_path / "model.joblib"
    record = tmp_path / "run.json"
    history = tmp_path / "history.csv"
    future = tmp_path / "future.csv"
    output = tmp_path / "out.csv"
    _write(_HISTORY, history, strict=False)
    _write(_FUTURE, future, scale=100, strict=False)
    with pytest.raises(SystemExit) as exc:
        _invoke(
            "train",
            history,
            "--features",
            "signal",
            "activity",
            "adjusted",
            "--record",
            record,
            "--save-model",
            model,
        )
    assert exc.value.code == 2
    assert "adjusted" in capsys.readouterr().err
    assert not record.exists() and not model.exists()
    _invoke("train", history, "--save-model", model)
    with pytest.raises(SystemExit) as exc:
        _invoke("predict", future, "--trusted-model", model, "--output", output)
    assert exc.value.code == 2
    assert "Check units for signal" in capsys.readouterr().err
    assert not output.exists()


def test_invalid_scores() -> None:
    """An empty evaluation cannot supply a performance baseline."""
    with pytest.raises(ValueError, match="at least one"):
        training.score([], "binary")
    with pytest.raises(ValueError):
        training.score([], "invalid")


def test_scan_without_training(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A leakage audit works without fitting or loading a model."""
    monkeypatch.setattr(cli, "training", None)
    monkeypatch.setattr(cli, "joblib", None)
    _invoke("scan", _HISTORY)
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    history = tmp_path / "history.csv"
    _write(_HISTORY, history, strict=False)
    with pytest.raises(SystemExit) as exc:
        _invoke("scan", history, "--features", "adjusted")
    assert exc.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "review"
    assert report["findings"] == [
        {
            "feature": "adjusted",
            "reason": "target_copy",
            "observations": 84,
            "related_feature": None,
        }
    ]
    with pytest.raises(SystemExit) as exc:
        _invoke("scan", _FUTURE)
    assert exc.value.code == 2
    assert not capsys.readouterr().out


def test_outcome_monitor_flags(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pass outcome limits through the CLI and alert on resolved rows."""
    model = tmp_path / "model.joblib"
    later = tmp_path / "later.csv"
    later.write_text(
        "decision_time,available_at,signal,activity,label_end,target\n"
        "2025-03-27T09:00Z,2025-03-27T08:58Z,0.2,44,2025-03-28T09:00Z,1\n"
        "2025-03-28T09:00Z,2025-03-28T08:58Z,-0.1,52,2025-03-29T09:00Z,1\n",
        encoding="utf-8",
    )
    _invoke("train", _HISTORY, "--save-model", model)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        _invoke(
            "monitor",
            later,
            "--trusted-model",
            model,
            "--labeled",
            "--as-of",
            "2025-03-29T09:00:00Z",
            "--min-samples",
            2,
            "--max-drift",
            1,
            "--max-target-drift",
            0,
            "--max-loss-drift",
            0,
            "--max-abs-bias",
            0,
        )
    assert exc.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["alerts"] == ["target_drift", "loss_drift", "abs_bias"]
    assert result["bias"] < 0
