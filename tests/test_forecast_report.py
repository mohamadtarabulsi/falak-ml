# SPDX-License-Identifier: SUL-1.0
"""Check the standalone panel forecast report and its optional CLI export."""

import html
import pathlib
import sys
from unittest import mock

import pandas as pd
import pytest

from falak_ml import __main__ as cli
from falak_ml import forecast

_DAILY = pathlib.Path(__file__).resolve().parents[1] / "examples" / "daily.csv"


def _invoke(output: pathlib.Path) -> None:
    argv = [
        "falak-ml",
        "forecast-panel",
        str(_DAILY),
        "--horizon",
        "7",
        "--windows",
        "10",
        "--output",
        str(output),
        "--report",
    ]
    with mock.patch.object(sys, "argv", argv):
        cli.main()


def test_cli_report(tmp_path: pathlib.Path) -> None:
    """Compare the auto forecasts and leaderboard with the exported CSVs."""
    output = tmp_path / "result"
    _invoke(output)
    page = (output / "report.html").read_text(encoding="utf-8")
    future = pd.read_csv(output / "future.csv")
    board = pd.read_csv(output / "leaderboard.csv")
    assert page.startswith("<!doctype html>")
    assert page.count('type="radio"') == page.count("<svg ") == 2
    assert page.count("<polygon ") == 2
    assert "Auto selects" in page
    for key in ("east", "west"):
        assert f">{key}</label>" in page
        first = future.query("unique_id == @key and model == 'auto'").iloc[0]
        assert f"<dd>{first.prediction:.2f}</dd>" in page
        assert f"<dd>{first.lower:.2f} to {first.upper:.2f}</dd>" in page
        assert f"<dd>{first.selected_model}</dd>" in page
    for row in board.itertuples():
        assert f"<td>{row.model}</td>" in page
        assert f"<td>{row.wape:.1%}</td>" in page
        assert f"<td>{row.coverage:.1%}</td>" in page


@pytest.mark.parametrize("value", [0.0, -3.0])
def test_single_date_and_untrusted_text(value: float) -> None:
    """Escape IDs and names, including the model shown without selection."""
    key = '<img src=x onerror="alert(1)"> & \''
    name = "</td><script>alert(1)</script>"
    panel = pd.DataFrame(
        {"ds": pd.date_range("2025", periods=9), "unique_id": key, "y": value}
    )
    result = forecast.run(
        panel,
        {name: forecast.seasonal(1)},
        horizon=1,
        windows=1,
        level=None,
        select=False,
        ensemble=False,
    )
    page = forecast.report(result)
    assert html.escape(key) in page
    assert f"<dd>{html.escape(name)}</dd>" in page
    assert "<img" not in page and "<script" not in page
    assert page.count("<circle ") == 2
    assert f"<dd>{value:.2f}</dd>" in page
    assert "<polygon " not in page and "<dd>—</dd>" in page
    assert "nan" not in page.lower()
    assert "lowest backtest MAE" in page


def test_overlapping_dates_and_missing_bounds() -> None:
    """Deduplicate actuals and break the interval ribbon across gaps."""
    panel = pd.DataFrame(
        {"ds": pd.date_range("2025", periods=18), "y": range(18)}
    )
    result = forecast.run(
        panel, {"lag": forecast.seasonal(1)}, horizon=5, windows=2, step=1
    )
    future = result.future
    future["lower"] = future["prediction"] - 1
    future["upper"] = future["prediction"] + 1
    future.loc[future["horizon"] == 3, ["lower", "upper"]] = float("nan")
    page = forecast.report(result)
    assert page.count("<circle ") == 6 + 5
    assert page.count("<polygon ") == 2
    assert "2 backtest origins" in page
    assert "<td>—</td><td>—</td>" in page


def test_failed_report_cleans_up(tmp_path: pathlib.Path) -> None:
    """Keep the CSVs and report together if HTML generation fails."""
    output = tmp_path / "result"
    with (
        mock.patch.object(
            forecast, "defaults", return_value={"lag": forecast.seasonal(1)}
        ),
        mock.patch.object(forecast, "report", side_effect=OSError("failed")),
        pytest.raises(SystemExit) as failure,
    ):
        _invoke(output)
    assert failure.value.code == 2
    assert not output.exists()
