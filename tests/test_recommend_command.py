# SPDX-License-Identifier: SUL-1.0
"""Tests the recommend command from file to files."""

import argparse
import importlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import recommend

command = importlib.import_module("falak_ml._commands.recommend")


def _run(*words):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    command.execute(parser.parse_args([str(word) for word in words]))


@pytest.fixture(name="file")
def _file(tmp_path):
    rng = np.random.default_rng(0)
    who = rng.integers(0, 60, 900)
    table = pd.DataFrame(
        {
            "who": who,
            "product": who % 3 * 10 + rng.integers(0, 10, 900),
            "date": pd.date_range("2026-01-01", periods=900, freq="h"),
        }
    )
    path = tmp_path / "shop.csv"
    table.to_csv(path, index=False)
    return path


def test_writes_lists_that_match_the_saved_model(file, capsys):
    _run(file, "--customer", "who", "--models", "similar", "--count", 3)
    folder = file.with_name("shop-recommend")
    lists = pd.read_csv(folder / "recommendations.csv")
    assert lists.groupby("customer").size().eq(3).all()
    assert len(lists) == 180
    model = recommend.Recommender.load(
        folder / "recommender.falak", trusted=True
    )
    again = model.recommend(count=3)
    assert list(again["item"]) == list(lists["item"].astype(str))
    # Names from a file are text. Numbers must still find them.
    one = model.recommend(5, count=3)
    assert list(one["item"]) == list(
        again.loc[again["customer"] == "5", "item"]
    )
    board = pd.read_csv(folder / "leaderboard.csv")
    assert set(board["model"]) == {"popular", "similar"}
    assert (folder / "report.txt").read_text().strip() in capsys.readouterr()[0]


def test_never_overwrites_results(file, tmp_path):
    (tmp_path / "old").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        _run(file, "--output", tmp_path / "old")
    with pytest.raises(ValueError, match="No file is named"):
        _run(tmp_path / "none.csv")
    with pytest.raises(ValueError, match="No file is named"):
        _run(file, "--items", tmp_path / "none.csv")


def test_item_table_brings_new_items(file, tmp_path):
    items = pd.DataFrame({"product": [*range(30), 77], "price": 5})
    items.to_csv(tmp_path / "items.csv", index=False)
    _run(
        *(file, "--customer", "who", "--items", tmp_path / "items.csv"),
        *("--models", "similar", "--output", tmp_path / "new"),
    )
    model = recommend.Recommender.load(
        tmp_path / "new" / "recommender.falak", trusted=True
    )
    assert model.similar("77").empty
