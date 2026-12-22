# SPDX-License-Identifier: SUL-1.0
"""The commands clean, unusual, use and find, and menus of saved models."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import _commands
from falak_ml import effects
from falak_ml import groups
from falak_ml import recommend
from falak_ml import survival
from falak_ml import tables
from falak_ml._commands import _saved
from falak_ml._commands import find


@pytest.fixture(name="run")
def _run(monkeypatch, tmp_path):
    """Runs the program in a new folder."""

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["falak-ml", *map(str, arguments)])
        __main__.main()

    monkeypatch.chdir(tmp_path)
    return run


def _people(count: int = 120) -> pd.DataFrame:
    """Makes customers whose calls decide who leaves and when."""
    rng = np.random.default_rng(0)
    calls = rng.poisson(2, count)
    return pd.DataFrame(
        {
            "calls": calls,
            "size": rng.normal(size=count).round(2),
            "coupon": rng.integers(0, 2, count),
            "months": rng.exponential(20 / (1 + calls)).round(1) + 0.1,
            "left": np.where(calls + rng.normal(size=count) > 2, "yes", "no"),
        }
    )


def test_clean_keeps_the_names_of_the_file(run, tmp_path, capsys):
    """The copy and the typo are gone, and each change is listed."""
    dates = pd.date_range("2026-01-01", periods=90)
    sales = np.random.default_rng(0).poisson(50, 90).astype(float)
    data = pd.DataFrame({"Day": dates, "Shop": "A", "Sold": sales})
    data = pd.concat([data, data.assign(Shop="B")], ignore_index=True)
    data.loc[60, "Sold"] = 50_000
    pd.concat([data, data[:1]]).to_csv("sales.csv", index=False)
    run("clean", "sales.csv")
    clean = pd.read_csv(tmp_path / "sales-clean" / "clean.csv")
    changes = pd.read_csv(tmp_path / "sales-clean" / "changes.csv")
    assert {"Day", "Shop", "Sold"} <= set(clean)
    assert len(clean) == 180
    assert clean["Sold"].max() < 100
    assert len(changes) == 2
    assert "180 rows ready" in capsys.readouterr().out


def test_unusual_reads_days_and_rows(run, tmp_path):
    """Both kinds write the list that they print."""
    dates = pd.date_range("2026-01-01", periods=90)
    sales = np.random.default_rng(0).poisson(50, 90)
    sales[40] = 0
    pd.DataFrame({"day": dates, "sold": sales}).to_csv("s.csv", index=False)
    run("unusual", "s.csv")
    found = pd.read_csv(tmp_path / "s-unusual" / "unusual.csv")
    assert found["ds"].tolist() == [str(dates[40].date())]
    _people().to_csv("people.csv", index=False)
    run("unusual", "people.csv", "--rows")
    assert len(pd.read_csv(tmp_path / "people-unusual/unusual.csv")) == 10


def _fitted(kind: str, data: pd.DataFrame):
    """Trains a small model of each kind that can answer new rows."""
    if kind == "table":
        return tables.TablePredictor("left").fit(data, preset="fast")
    if kind == "time":
        model = survival.SurvivalPredictor("months", "left", happened="yes")
        return model.fit(data, ["cox"])
    if kind == "groups":
        return groups.GroupFinder().fit(data[["calls", "size"]])
    return effects.UpliftPredictor("coupon", "months", random=True).fit(
        data[["calls", "size", "coupon", "months"]]
    )


@pytest.mark.parametrize(
    "kind, column",
    [
        ("table", "chance of yes"),
        ("time", "typically happens"),
        ("groups", "group"),
        ("uplift", "expected_change"),
    ],
)
def test_saved_models_answer_new_rows(kind, column, run, tmp_path, capsys):
    """The menu offers it first, and the command writes one line per row."""
    data = _people()
    _fitted(kind, data).save("model.falak")
    data[:15].to_csv("new.csv", index=False)
    first = _saved.overview(tmp_path / "model.falak").questions[0]
    assert first.command[0] == "use" and "--new" in first.command
    run("use", "model.falak", "--new", "new.csv", "--trusted")
    found = pd.read_csv(tmp_path / "model-use" / "predictions.csv")
    assert len(found) == 15
    assert found[column].notna().all()
    capsys.readouterr()
    run("use", "model.falak", "--trusted")
    assert len(capsys.readouterr().out) > 100


def test_saved_lists_find_the_customers(run, tmp_path):
    """The dates in the first column are no customers."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=300, freq="6h"),
            "customer": rng.integers(0, 25, 300),
            "product": rng.integers(0, 12, 300),
        }
    )
    recommend.Recommender().fit(data, ["popular"]).save("lists.falak")
    data[:9].to_csv("new.csv", index=False)
    run("use", "lists.falak", "--new", "new.csv", "--trusted")
    found = pd.read_csv(tmp_path / "lists-use" / "predictions.csv")
    assert set(found["customer"]) == set(data["customer"][:9])


def test_models_open_only_with_trust(run, capsys):
    """A file from a stranger isn't opened by mistake."""
    _fitted("table", _people()).save("model.falak")
    with pytest.raises(SystemExit):
        run("use", "model.falak")
    assert "--trusted" in capsys.readouterr().err


@pytest.mark.parametrize(
    "words, page",
    [
        ("which customers will cancel", "survival"),
        ("days when it was sold out", "out-of-stock"),
        ("what happens if I change the price", "what-if"),
        ("does my data leak the answer", "input-leaks"),
        ("holidays", "events"),
        ("alike customers", "groups"),
        ("ad spend on tv", "marketing-spend"),
        ("open a saved model", "saved-models"),
    ],
)
def test_a_description_finds_its_guide(words, page):
    """The right page is among the first ones."""
    assert page in find.search(words)


def test_find_lists_every_command(run, capsys):
    """No command for users is missing, also if no guide fits."""
    run("find", "zzz")
    printed = capsys.readouterr().out
    assert "Nothing here mentions 'zzz'" in printed
    assert set(find.QUESTIONS) == set(_commands.MODULES) - {"start", "find"}
    assert all(f"falak-ml {name} " in printed for name in find.QUESTIONS)
    assert all(page in find.guides() for page, _ in find.QUESTIONS.values())
