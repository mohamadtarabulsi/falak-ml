# SPDX-License-Identifier: SUL-1.0
"""The model-trial command on one file of past forecasts."""

import argparse

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml._commands import model_trial


def _past(days=60, ahead=1):
    """Returns forecasts for two shops, `ahead` days from every origin."""
    rng = np.random.default_rng(3)
    origins = pd.date_range("2025-01-01", periods=days)
    sales = {
        (shop, day): 50 + rng.normal(0, 5)
        for shop in ("north", "south")
        for day in pd.date_range("2025-01-01", periods=days + ahead)
    }
    rows = [
        {
            "unique_id": shop,
            "origin": origin,
            "ds": origin + pd.Timedelta(days=step),
            "y": sales[shop, origin + pd.Timedelta(days=step)],
        }
        for origin in origins
        for shop in ("north", "south")
        for step in range(ahead)
    ]
    data = pd.DataFrame(rows)
    noise = rng.normal(0, 1, (2, len(data)))
    return data.assign(old=data["y"] + 6 * noise[0], new=data["y"] + noise[1])


def _run(path, *options, columns=("old", "new")):
    parser = argparse.ArgumentParser()
    model_trial.add_arguments(parser)
    names = ["--live", columns[0], "--new", columns[1]]
    model_trial.execute(parser.parse_args([str(path), *names, *options]))


@pytest.mark.parametrize("ahead", [1, 3])
def test_the_better_column_wins(tmp_path, capsys, ahead):
    data = _past(ahead=ahead)
    if ahead == 1:
        data = data.drop(columns="origin")
    data.to_csv(tmp_path / "past.csv", index=False)
    _run(tmp_path / "past.csv")
    printed = capsys.readouterr().out
    assert printed.startswith("Switch to the new model.")
    folder = tmp_path / "past-model-trial"
    assert (folder / "report.txt").read_text(encoding="utf-8") in printed
    dates = pd.read_csv(folder / "dates.csv")
    assert len(dates) == 60
    # Every date holds the plain average of its absolute errors.
    errors = (data["old"] - data["y"]).abs()
    expected = errors.groupby(data.get("origin", data["ds"])).mean()
    np.testing.assert_allclose(dates["live"], expected)
    # The log can be opened again and still says the same.
    trial = forecast.ModelTrial(
        "live", "new", folder / "trial.db", freq="D", metric="mae", replay=True
    )
    assert str(trial.report()) in printed


def test_any_column_names_are_read(tmp_path, capsys):
    """The report says which columns were found."""
    names = {"unique_id": "Shop", "ds": "Day", "y": "Sold", "old": "Sheet"}
    data = _past().drop(columns="origin").rename(columns=names)
    data["Day"] = data["Day"].dt.strftime("%m/%d/%Y")
    data["Sold"] = [f"${value:.6f}" for value in data["Sold"]]
    data.to_csv(tmp_path / "past.csv", index=False, sep=";")
    _run(tmp_path / "past.csv", columns=("Sheet", "new"))
    printed = capsys.readouterr().out
    assert printed.startswith("Switch to the new model.")
    assert "read 'Day' as date, 'Sold' as actual" in printed


def test_the_worse_column_never_wins(tmp_path, capsys):
    _past().to_csv(tmp_path / "past.csv", index=False)
    _run(tmp_path / "past.csv", columns=("new", "old"))
    assert "Switch" not in capsys.readouterr().out


def test_rows_without_an_outcome_wait(tmp_path, capsys):
    data = _past().drop(columns="unique_id").iloc[::2]
    data = data.drop_duplicates("ds").reset_index(drop=True)
    data.loc[data.index[-3:], "y"] = np.nan
    data.to_csv(tmp_path / "past.csv", index=False)
    _run(tmp_path / "past.csv", "--output", str(tmp_path / "result"))
    assert "3 forecast dates waiting" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change, columns, message",
    [
        (
            lambda data: data,
            ("old", "nwe"),
            "No column 'nwe'. The table has 'unique_id'",
        ),
        (lambda data: data, ("old", "old"), "must name two columns"),
        (
            lambda data: data.assign(y=data["y"] + data.index),
            ("old", "new"),
            "has several actual values",
        ),
    ],
)
def test_a_wrong_file_leaves_no_folder(tmp_path, change, columns, message):
    change(_past(ahead=2)).to_csv(tmp_path / "past.csv", index=False)
    with pytest.raises(ValueError, match=message):
        _run(tmp_path / "past.csv", columns=columns)
    assert not (tmp_path / "past-model-trial").exists()


def test_existing_results_are_kept(tmp_path):
    _past().to_csv(tmp_path / "past.csv", index=False)
    (tmp_path / "past-model-trial").mkdir()
    with pytest.raises(ValueError, match="already exists. Choose another"):
        _run(tmp_path / "past.csv")
    with pytest.raises(ValueError, match="No file is named"):
        _run(tmp_path / "missing.csv")
