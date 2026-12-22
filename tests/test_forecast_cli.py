# SPDX-License-Identifier: SUL-1.0
"""Exercise the panel forecasting command and its exported tables."""

import json
import pathlib
import subprocess
import sys
from unittest import mock

import pandas as pd
import pytest

from falak_ml import __main__ as cli
from falak_ml import forecast

_DAILY = pathlib.Path(__file__).resolve().parents[1] / "examples" / "daily.csv"


def _invoke(source: pathlib.Path, output: pathlib.Path, *args: object) -> None:
    argv = [
        "falak-ml",
        "forecast-panel",
        str(source),
        "--output",
        str(output),
        *map(str, args),
    ]
    with mock.patch.object(sys, "argv", argv):
        cli.main()


def _manifest(output: pathlib.Path) -> dict:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def test_daily_example(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Recompute each reported MAE from the published historical predictions."""
    output = tmp_path / "result"
    _invoke(_DAILY, output, "--horizon", 7, "--windows", 10)
    assert {file.name for file in output.iterdir()} == {
        "manifest.json",
        "leaderboard.csv",
        "backtest.csv",
        "future.csv",
    }
    settings = _manifest(output)
    assert settings["input"] == str(_DAILY)
    assert settings["horizon"] == settings["step"] == settings["season"] == 7
    assert settings["windows"] == 10
    assert settings["level"] == 0.9
    assert settings["models"] == ["seasonal", "ridge", "forest"]
    assert settings["known"] == []
    assert settings["ensemble"] and settings["select"]
    past = pd.read_csv(output / "backtest.csv")
    future = pd.read_csv(output / "future.csv")
    scores = pd.read_csv(output / "leaderboard.csv").set_index("model")
    assert "actual" not in future and "Unnamed: 0" not in past
    assert set(future["unique_id"]) == {"east", "west"}
    assert future["ds"].min() == "2025-04-07"
    assert future["ds"].max() == "2025-04-13"
    assert set(scores.index) == {*settings["models"], "ensemble", "auto"}
    assert scores["mae"].is_monotonic_increasing
    printed = capsys.readouterr().out
    for model, row in scores.iterrows():
        assert model in printed
        assert (future["model"] == model).sum() == 14
        rows = past[past["model"] == model]
        assert len(rows) == row["n"] == 140
        errors = (rows["prediction"] - rows["actual"]).abs()
        assert row["mae"] == pytest.approx(errors.mean())


def test_known_features_and_models(tmp_path: pathlib.Path) -> None:
    """Run two regressors with scheduled inputs and a restricted history."""
    source = tmp_path / "hourly.csv"
    output = tmp_path / "result"
    pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=42, freq="h"),
            "y": [*range(40), None, None],
            "promo": [0, 1] * 21,
            "price": range(42),
            "known_at": "2024-12-01",
        }
    ).to_csv(source, index=False)
    _invoke(
        source,
        output,
        "--horizon",
        2,
        "--windows",
        3,
        "--step",
        1,
        "--season",
        4,
        "--freq",
        "h",
        "--max-history",
        24,
        "--level",
        0.75,
        "--known",
        "promo",
        "--known",
        "price",
        "--model",
        "ridge",
        "--model",
        "forest",
    )
    settings = _manifest(output)
    assert settings["known"] == ["promo", "price"]
    assert settings["freq"] == "h"
    assert settings["season"] == 4
    assert settings["step"] == 1
    assert settings["max_history"] == 24
    assert settings["level"] == 0.75
    past = pd.read_csv(output / "backtest.csv")
    assert set(past["n_train"]) == {24}
    assert {"ridge", "forest"} <= set(past["model"])


def test_no_overwrite(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject even an empty existing directory before fitting any model."""
    output = tmp_path / "result"
    output.mkdir()
    with mock.patch.object(forecast, "run") as run:
        with pytest.raises(SystemExit):
            _invoke(_DAILY, output, "--horizon", 1, "--windows", 1)
        assert "already exists" in capsys.readouterr().err
        assert not list(output.iterdir())
        old = output / "future.csv"
        old.write_text("original", encoding="utf-8")
        with pytest.raises(SystemExit):
            _invoke(_DAILY, output, "--horizon", 1, "--windows", 1)
        assert old.read_text(encoding="utf-8") == "original"
        run.assert_not_called()


def test_invalid_windows(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invalid parameter combinations leave no output behind."""
    output = tmp_path / "result"
    with pytest.raises(SystemExit) as failure:
        _invoke(_DAILY, output, "--horizon", 7, "--windows", 0)
    assert failure.value.code == 2
    assert "windows" in capsys.readouterr().err
    assert not output.exists()


def test_failed_manifest(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Do not leave partial results if the final file cannot be written."""
    output = tmp_path / "result"
    with mock.patch.object(
        pathlib.Path, "write_text", side_effect=OSError("disk full")
    ):
        with pytest.raises(SystemExit):
            _invoke(_DAILY, output, "--horizon", 1, "--windows", 1)
    assert "disk full" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("module", ["pandas", "sklearn"])
def test_missing_forecast_dependencies(
    module: str, tmp_path: pathlib.Path
) -> None:
    """A base install can parse commands and gives the right install hint."""
    code = (
        f"import sys; sys.modules[{module!r}] = None; "
        "from falak_ml import __main__; "
        "assert 'falak_ml.forecast' not in sys.modules; "
        "__main__.main()"
    )
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "forecast-panel",
            _DAILY,
            "--horizon",
            "1",
            "--windows",
            "1",
            "--output",
            tmp_path / "result",
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert process.returncode == 2, process.stderr
    assert "falak-ml[forecast]" in process.stderr
    assert "Traceback" not in process.stderr


@pytest.mark.parametrize("report", [False, True])
def test_select_and_hold_out(tmp_path, capsys, report):
    output = tmp_path / "forecast"
    lineup = (
        ["--model", "ridge", "--model", "naive"]
        if report
        else ["--preset", "fast"]
    )
    _invoke(
        _DAILY,
        output,
        "--windows",
        7,
        "--horizon",
        1,
        "--holdout",
        4,
        "--direction",
        "--ensemble-size",
        1,
        *lineup,
        *(["--report"] if report else []),
    )
    settings = _manifest(output)
    assert settings["holdout"] == 4
    assert list(settings["weights"].values()) == [1.0]
    expected = {"ridge", "naive"}
    if not report:
        expected.update(["direction", "seasonal", "ridge_direct"])
        assert settings["preset"] == "fast"
    assert set(settings["models"]) == expected
    assert set(settings["weights"]) <= expected
    validation = pd.read_csv(output / "validation.csv")
    assert set(validation["model"]) == expected | {"blend"}
    assert (validation["n"] == 14).all()
    test = pd.read_csv(output / "backtest.csv")
    assert len(test) == 8
    assert pd.Timestamp(settings["cutoff"]) == pd.Timestamp(
        test["origin"].min()
    )
    scores = pd.read_csv(output / "leaderboard.csv")
    assert scores["n"].tolist() == [8]
    assert "miss_rate" in scores
    assert scores["model"].tolist() == ["blend"]
    assert (output / "report.html").exists() == report
    assert "Weights" in capsys.readouterr().out


@pytest.mark.parametrize(
    "options",
    [
        ("--ensemble-size", 4),
        ("--preset", "balanced"),
        ("--holdout", 3, "--preset", "fast", "--model", "ridge"),
        ("--holdout", 0),
        ("--holdout", 4, "--ensemble-size", 0),
    ],
)
def test_reject_invalid_holdout(tmp_path, options):
    output = tmp_path / "out"
    with pytest.raises(SystemExit):
        _invoke(_DAILY, output, "--horizon", 1, "--windows", 4, *options)
    assert not output.exists()
