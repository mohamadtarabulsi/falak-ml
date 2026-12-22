# SPDX-License-Identifier: SUL-1.0
"""The two check commands must pass every option on and never overwrite."""

import argparse
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import checks
from falak_ml._commands import check_forecasts
from falak_ml._commands import check_model
from falak_ml.forecast import past_forecasts


def run(command, *words) -> None:
    """Runs a command the way the program does."""
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    command.execute(parser.parse_args(list(map(str, words))))


@pytest.fixture(name="sales")
def fixture_sales(tmp_path):
    """Outcomes and two forecasters with a range, in one file."""
    random = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=90)
    actual = 100 + random.normal(0, 5, 90)
    frame = pd.DataFrame({"when": dates, "was": actual})
    frame["ours"] = 100 + random.normal(0, 1, 90)
    frame["theirs"] = 110 + random.normal(0, 1, 90)
    frame["from"], frame["to"] = 95.0, 105.0
    frame.to_csv(tmp_path / "sales.csv", index=False)
    return tmp_path / "sales.csv"


def test_check_forecasts_gives_the_report_of_the_function(sales, capsys):
    words = ["--date", "when", "--actual", "was", "--forecast", "ours"]
    words += ["--lower", "from", "--upper", "to", "--level", 0.5]
    run(check_forecasts, sales, *words, "--ahead", 2, "--season", 7)
    expected = past_forecasts.check_forecasts(
        sales,
        date="when",
        actual="was",
        forecast="ours",
        lower="from",
        upper="to",
        level=0.5,
        ahead=2,
        season=7,
    )
    folder = sales.with_name("sales-check-forecasts")
    printed = capsys.readouterr().out
    assert printed.startswith(expected.report())
    assert str(folder) in printed
    stored = (folder / "report.txt").read_text(encoding="utf-8")
    assert stored == f"{expected.report()}\n"
    with pytest.raises(FileExistsError, match="already exists"):
        run(check_forecasts, sales, *words)


def test_check_forecasts_ranks_several_columns(sales, tmp_path):
    words = ["--date", "when", "--actual", "was", "--output", tmp_path / "out"]
    run(check_forecasts, sales, *words, "--forecast", "theirs", "ours")
    ranked = pd.read_csv(tmp_path / "out" / "forecasters.csv")
    assert ranked["model"].tolist() == ["ours", "theirs"]


def test_check_model_needs_trust_and_runs_the_chosen_checks(tmp_path, capsys):
    random = np.random.default_rng(0)
    frame = pd.DataFrame(random.normal(size=(600, 2)), columns=["a", "b"])
    frame["y"] = 3 * frame["a"] + random.normal(size=600)
    model = linear_model.LinearRegression().fit(
        frame[["a", "b"]][:300], frame["y"][:300]
    )
    path, data = tmp_path / "model.joblib", tmp_path / "data.csv"
    joblib.dump(model, path)
    frame[300:].to_csv(data, index=False)
    words = [path, data, "--target", "y", "--checks", "baseline", "missing"]
    with pytest.raises(ValueError, match="--trusted"):
        run(check_model, *words)
    folder = tmp_path / "model-check-model"
    assert not folder.exists()
    run(check_model, *words, "--trusted")
    expected = checks.check_model(
        model, data, "y", checks=["baseline", "missing"]
    )
    assert capsys.readouterr().out.startswith(expected.report())
    stored = pd.read_csv(folder / "checks.csv")
    assert stored["name"].tolist() == ["baseline", "missing"]
    assert stored["status"].tolist() == ["pass", "fail"]
    with pytest.raises(FileExistsError, match="already exists"):
        run(check_model, *words, "--trusted")


def test_commands_start_without_pandas():
    code = (
        "import sys; from falak_ml._commands import check_forecasts, "
        "check_model; sys.exit('pandas' in sys.modules)"
    )
    assert (
        subprocess.run([sys.executable, "-c", code], check=False).returncode
        == 0
    )
