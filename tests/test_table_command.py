# SPDX-License-Identifier: SUL-1.0
"""Checks predictions for a table from the command line."""

import argparse

import numpy as np
import pandas as pd
import pytest

from falak_ml._commands import table
from falak_ml.tables import _media_embed
from tests import media_data


def _homes(folder) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    size = rng.uniform(0, 10, 80)
    homes = pd.DataFrame({"size": size, "price": 3 * size + 1})
    homes["price"] += rng.normal(0, 1.5, 80)
    homes.to_csv(folder / "homes.csv", index=False)
    homes.drop(columns="price").head(5).to_csv(folder / "new.csv", index=False)
    return homes


def _run(*words) -> None:
    parser = argparse.ArgumentParser()
    table.add_arguments(parser)
    table.execute(parser.parse_args([*map(str, words), "--quality", "fast"]))


def test_command_writes_predictions_to_a_new_folder(tmp_path, capsys):
    """The command predicts new rows and never overwrites a folder."""
    homes = _homes(tmp_path)
    output = tmp_path / "result"
    words = [tmp_path / "homes.csv", "--target", "price"]
    words += ["--new", tmp_path / "new.csv", "--output", output]
    _run(*words)
    assert "beats always guessing the average" in capsys.readouterr().out
    found = pd.read_csv(output / "predictions.csv")
    assert list(found) == ["size", "price", "price lower", "price upper"]
    assert np.abs(found["price"] - homes["price"].head(5)).max() < 6
    assert (found["price lower"] < found["price"]).all()
    assert (found["price upper"] > found["price"]).all()
    assert {path.name for path in output.iterdir()} == {
        "columns.csv",
        "held_out.csv",
        "leaderboard.csv",
        "model.falak",
        "predictions.csv",
        "report.txt",
    }
    with pytest.raises(ValueError, match="already exists"):
        _run(*words)


def test_command_adds_the_chance_of_each_class(tmp_path, capsys, monkeypatch):
    """Photos are found next to the table, and gaps are listed."""
    pytest.importorskip("PIL.Image")
    monkeypatch.setattr(_media_embed, "installed", lambda model: False)
    shop = media_data.shop(tmp_path, 60)
    shop["kind"] = np.where(shop.pop("price") > 60, "dear", "cheap")
    shop.loc[0, "photo"] = "gone.png"
    shop.to_csv(tmp_path / "shop.csv", index=False)
    output = tmp_path / "result"
    with pytest.warns(UserWarning, match="gone.png"):
        _run(
            tmp_path / "shop.csv",
            *("--target", "kind", "--output", output),
            *("--new", tmp_path / "shop.csv"),
            *("--cache", tmp_path / "cache"),
        )
    assert "log loss" in capsys.readouterr().out
    found = pd.read_csv(output / "predictions.csv")
    chances = found[["chance of cheap", "chance of dear"]]
    np.testing.assert_allclose(chances.sum(axis=1), 1)
    likely = np.where(chances.iloc[:, 0] > 0.5, "cheap", "dear")
    assert (found["kind"] == likely).all()
    unread = pd.read_csv(output / "unread_files.csv")
    assert unread["file"].tolist() == ["gone.png"]
    assert (tmp_path / "cache").is_dir()


def test_wrong_file_names_show_up_before_training(tmp_path):
    """Nothing is written when the new table can't be read."""
    _homes(tmp_path)
    with pytest.raises(OSError, match="wrong.csv"):
        _run(
            *(tmp_path / "homes.csv", "--target", "price"),
            *("--new", tmp_path / "wrong.csv"),
            *("--output", tmp_path / "result"),
        )
    assert not (tmp_path / "result").exists()


def test_a_spreadsheet_from_a_beginner_works(tmp_path, capsys):
    """Semicolons, dollar signs and another case of the name are fine."""
    homes = _homes(tmp_path)
    rents = 1000 * homes["price"] + 5000
    homes["price"] = [f"${rent:,.0f}" for rent in rents]
    homes.columns = ["Size", "Monthly Rent"]
    homes.to_csv(tmp_path / "rents.csv", sep=";", index=False)
    _run(tmp_path / "rents.csv", "--target", "monthly rent")
    assert "Predicts Monthly Rent as a number" in capsys.readouterr().out
    assert (tmp_path / "rents-table" / "report.txt").exists()
    with pytest.raises(ValueError, match="No column 'rent' in .*Monthly Rent"):
        _run(
            *(tmp_path / "rents.csv", "--target", "rent"),
            *("--output", tmp_path / "other"),
        )


def test_blank_answers_are_filled_in(tmp_path, capsys):
    """The rows without an answer are predicted, not learned as a class."""
    homes = _homes(tmp_path)
    kinds = pd.Series(np.where(homes["price"] > 16, "large", "small"))
    homes["price"] = kinds.where(homes.index % 10 != 3, " ")
    homes.to_csv(tmp_path / "kinds.csv", index=False)
    _run(tmp_path / "kinds.csv", "--target", "price")
    printed = capsys.readouterr().out
    assert "which of 2 classes price is: large, small" in printed
    assert "Predicted price in 8 rows" in printed
    found = pd.read_csv(tmp_path / "kinds-table" / "predictions.csv")
    np.testing.assert_allclose(found["size"], homes["size"].iloc[3::10])
    assert (found["price"].to_numpy() == kinds.iloc[3::10]).mean() > 0.7
    tested = pd.read_csv(tmp_path / "kinds-table" / "held_out.csv")
    assert tested["row"].tolist() == [n for n in range(80) if n % 10 != 3]


def test_photos_of_rows_without_an_answer_are_found(tmp_path, monkeypatch):
    """File names count from the folder of the table for blank rows too."""
    pytest.importorskip("PIL.Image")
    monkeypatch.setattr(_media_embed, "installed", lambda model: False)
    shop = media_data.shop(tmp_path, 60)
    shop.loc[55:, "price"] = np.nan
    shop.to_csv(tmp_path / "shop.csv", index=False)
    _run(tmp_path / "shop.csv", "--target", "price")
    output = tmp_path / "shop-table"
    assert len(pd.read_csv(output / "predictions.csv")) == 5
    assert not (output / "unread_files.csv").exists()
