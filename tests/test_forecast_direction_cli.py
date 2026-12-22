# SPDX-License-Identifier: SUL-1.0
"""Exercise opt-in directional forecasts, exports and reporting."""

import json
import pathlib
import sys
from unittest import mock

import pandas as pd
import pytest

from falak_ml import __main__ as cli
from falak_ml import forecast


def _invoke(source: pathlib.Path, output: pathlib.Path, *flags: str) -> dict:
    argv = [
        "falak-ml",
        "forecast-panel",
        str(source),
        "--horizon",
        "3",
        "--windows",
        "1",
        "--season",
        "3",
        "--output",
        str(output),
        "--report",
        *flags,
    ]
    with mock.patch.object(sys, "argv", argv):
        cli.main()
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def test_direction_exports(tmp_path: pathlib.Path) -> None:
    """Verify the shared reference, one wrong move and all three labels."""
    source = tmp_path / "panel.csv"
    output = tmp_path / "result"
    pd.DataFrame(
        {
            "ds": pd.date_range("2025", periods=12),
            "y": [1, 2, 3, 1, 2, 3, 8, 5, 6, 9, 2, 5],
        }
    ).to_csv(source, index=False)
    # Align all predictions to isolate direction scoring from model selection.
    lag = forecast.seasonal(3)
    with (
        mock.patch.object(forecast, "defaults", return_value={"lag": lag}),
        mock.patch.object(
            forecast, "direction_model", return_value=lag
        ) as model,
    ):
        settings = _invoke(source, output, "--direction")
    model.assert_called_once_with(lags=(1, 2, 3), windows=(3,))
    assert settings["direction"] is True
    assert settings["models"] == ["lag", "classifier"]
    past = pd.read_csv(output / "backtest.csv")
    future = pd.read_csv(output / "future.csv")
    assert past["reference"].eq(6).all()
    assert future["reference"].eq(5).all()
    board = pd.read_csv(output / "leaderboard.csv").set_index("model")
    assert board.loc["lag", "n_misses"] == 1
    assert board.loc["lag", "miss_rate"] == pytest.approx(1 / 3)
    assert board.loc["lag", "direction_accuracy"] == pytest.approx(2 / 3)
    page = (output / "report.html").read_text(encoding="utf-8")
    assert (
        "<th>Misses</th><th>Miss rate</th><th>Direction accuracy</th>" in page
    )
    assert "<td>1</td><td>33.3%</td><td>66.7%</td>" in page
    for label in ("Up", "Down", "Flat"):
        assert f"<td>{label}</td><td>5.00</td>" in page


@pytest.mark.parametrize("direction", [False, True])
def test_daily_models(tmp_path: pathlib.Path, direction: bool) -> None:
    """Only add the real classifier and direction metrics on request."""
    source = (
        pathlib.Path(__file__).resolve().parents[1] / "examples" / "daily.csv"
    )
    output = tmp_path / "result"
    flags = ("--direction",) if direction else ()
    settings = _invoke(source, output, *flags)
    assert ("direction" in settings) == direction
    assert ("classifier" in settings["models"]) == direction
    for table in ("backtest.csv", "future.csv"):
        data = pd.read_csv(output / table)
        if direction:
            assert data["reference"].notna().all()
        assert ("classifier" in data["model"].values) == direction
    board = pd.read_csv(output / "leaderboard.csv")
    for name in ("n_misses", "miss_rate", "direction_accuracy"):
        assert (name in board) == direction
    page = (output / "report.html").read_text(encoding="utf-8")
    assert ("<th>Direction accuracy</th>" in page) == direction
    assert ("<th>Reference</th>" in page) == direction
    assert ("ranked by miss rate" in page) == direction


def test_custom_catalog_models(tmp_path: pathlib.Path) -> None:
    """Keep explicit model names in order without inserting defaults."""
    source = pathlib.Path(__file__).parents[1] / "examples" / "daily.csv"
    output = tmp_path / "explicit"
    settings = _invoke(
        source, output, "--model", "mean", "--model", "drift", "--direction"
    )
    assert settings["models"] == ["mean", "drift"]
    rows = pd.read_csv(output / "future.csv")
    assert set(rows.model) == {"mean", "drift", "ensemble", "auto", "vote"}


@pytest.mark.parametrize("names", [("bogus",), ("mean", "mean")])
def test_invalid_catalog_request(tmp_path: pathlib.Path, names) -> None:
    """Reject unknown and repeated names before generating any files."""
    source = pathlib.Path(__file__).parents[1] / "examples" / "daily.csv"
    flags = [flag for name in names for flag in ("--model", name)]
    output = tmp_path / "invalid"
    with pytest.raises((ValueError, SystemExit)):
        _invoke(source, output, *flags)
    assert not output.exists()


def test_joint_objective_exports(tmp_path: pathlib.Path) -> None:
    """Both the chosen score and miss cost survive a command-line run."""
    source = tmp_path / "panel.csv"
    output = tmp_path / "result"
    pd.DataFrame(
        {"ds": pd.date_range("2025", periods=12), "y": range(12)}
    ).to_csv(source, index=False)
    settings = _invoke(
        source,
        output,
        "--metric",
        "smape",
        "--direction-penalty",
        "10",
        "--model",
        "mean",
    )
    assert settings["direction_penalty"] == 10
    assert settings["metric"] == "smape"
    board = pd.read_csv(output / "leaderboard.csv")
    assert board.loss.tolist() == pytest.approx(
        (board.smape + 10 * board.miss_rate).tolist()
    )
    page = (output / "report.html").read_text(encoding="utf-8")
    assert "sMAPE" in page
    assert "plus 10 times the miss rate" in page
