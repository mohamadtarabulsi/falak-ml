# SPDX-License-Identifier: SUL-1.0
"""Automatic runs from a raw table to a tested forecast."""

import dataclasses
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml._commands import auto as auto_command
from falak_ml import _arguments
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _auto_report
from falak_ml.forecast import _pretrained_presets
from falak_ml.forecast import advanced, auto, Predictor, Settings

# Two quick models keep these runs short.
_QUICK = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}


def _sales(stores=("north", "south"), days=120, ahead=0):
    """Weekly sales where a promotion adds half to the usual level."""
    rng = np.random.default_rng(3)
    parts = []
    for size, store in enumerate(stores, 1):
        promo = (np.arange(days + ahead) % 5 == 0).astype(int)
        week = 1 + 0.3 * np.sin(np.arange(days + ahead) * 2 * np.pi / 7)
        sales = 100 * size * (week + 0.5 * promo) + rng.normal(size=len(week))
        part = pd.DataFrame(
            {
                "Date": pd.date_range("2026-01-01", periods=days + ahead),
                "Store": store,
                "Sales": sales,
                "Promo": promo,
            }
        )
        part.loc[days:, "Sales"] = np.nan
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _run(data, horizon=7, **options):
    change = {**_QUICK, **options.pop("change", {})}
    return auto(
        data,
        horizon,
        quality="fast",
        pretrained=False,
        change=change,
        **options,
    )


def test_raw_table_to_forecast():
    result = _run(_sales(ahead=7), "1 week")
    table = result.forecast
    assert list(table) == ["Store", "Date", "forecast", "low", "high"]
    assert table["Date"].min() == pd.Timestamp("2026-05-01")
    assert table.groupby("Store").size().to_dict() == {"north": 7, "south": 7}
    assert (table["low"] <= table["high"]).all()
    # The promotion is known ahead and moves the forecast.
    assert result.settings.known == ["Promo"]
    truth = _sales(days=127).groupby("Store").tail(7)["Sales"].to_numpy()
    error = np.abs(table["forecast"].to_numpy() / truth - 1)
    assert error.mean() < 0.1


def test_source_is_left_alone():
    data = _sales()
    before = data.copy(deep=True)
    _run(data)
    pd.testing.assert_frame_equal(data, before)


def test_columns_may_have_numbers_as_names():
    data = _sales().drop(columns="Promo")
    expected = _run(data).forecast
    result = _run(data.rename(columns={"Sales": 2026}), target="2026")
    pd.testing.assert_frame_equal(result.forecast, expected)
    named = data.set_axis(range(3), axis=1)
    assert list(_run(named).forecast)[:2] == ["1", "0"]
    named["0"] = 1.0
    with pytest.raises(ValueError, match="distinct column names"):
        _run(named)


def test_advanced_repeats_an_automatic_run(tmp_path):
    data = _sales(ahead=7)
    first = _run(data)
    first.settings.save(tmp_path / "settings.json")
    again = advanced(data, tmp_path / "settings.json")
    pd.testing.assert_frame_equal(first.forecast, again.forecast)
    assert set(again.choices["reason"]) == {"from the saved settings"}
    assert "- Dates: Date (from the saved settings)" in str(again)


def test_only_your_own_choices_are_called_yours(tmp_path):
    data = _sales()
    settings = _run(data).settings
    settings.save(tmp_path / "settings.json")
    edited = advanced(data, tmp_path / "settings.json", level=0.5)
    reasons = edited.choices.set_index("setting")["reason"]
    assert reasons.pop("level") == "you chose it"
    assert set(reasons) == {"from the saved settings"}
    mine = advanced(data, dataclasses.asdict(settings))
    assert set(mine.choices["reason"]) == {"you chose it"}


def test_advanced_applies_changes():
    data = _sales()
    settings = _run(data).settings
    wide = advanced(data, settings, level=0.95).forecast
    slim = advanced(data, settings, level=0.5).forecast
    assert (wide["high"] - wide["low"]).sum() > (
        slim["high"] - slim["low"]
    ).sum()


def test_advanced_decides_nothing():
    with pytest.raises(ValueError, match="Nothing is decided for you"):
        advanced(_sales(), {"horizon": 7})


def test_answer_in_disguise_is_left_out():
    data = _sales()
    data["Revenue"] = data["Sales"] * 3
    # Tomorrow's sales in today's row are a leak too.
    data["Next"] = data.groupby("Store")["Sales"].shift(-1).fillna(0)
    result = _run(data, target="Sales")
    used = {*result.settings.known, *result.settings.past}
    assert "Next" not in used
    assert any("gives the answer away" in note for note in result.notes)


def test_an_input_that_was_not_checked_is_kept():
    data = _sales(days=35, ahead=2)
    weather = np.random.default_rng(1).normal(size=len(data))
    data["Weather"] = weather
    data["Sales"] += 50 * weather
    result = _run(data, 2, target="Sales")
    assert "Weather" in result.settings.known
    assert not any("answer away" in note for note in result.notes)


def test_pauses_ends_and_late_starts():
    data = _sales(stores=("a", "b", "c", "d"))
    day = data["Date"]
    paused = data["Store"].eq("b") & day.gt("2026-02-01") & day.lt("2026-03-01")
    ended = data["Store"].eq("c") & day.gt("2026-03-01")
    late = data["Store"].eq("d") & day.lt("2026-04-20")
    result = _run(data[~(paused | ended | late)])
    assert set(result.forecast["Store"]) == {"a", "b", "d"}
    assert any(note.startswith("b starts on") for note in result.notes)
    assert any(note.startswith("c stopped on") for note in result.notes)


def test_orders_become_daily_totals():
    rng = np.random.default_rng(0)
    minutes = np.sort(rng.integers(0, 100 * 24 * 60, 3_000))
    data = pd.DataFrame(
        {
            "created at": pd.Timestamp("2026-01-01")
            + pd.to_timedelta(minutes, unit="min"),
            "amount": rng.gamma(2, 20, 3_000),
        }
    )
    result = _run(data)
    assert (result.settings.combine, result.settings.freq) == ("sum", "D")
    daily = data["amount"].sum() / 100
    assert result.forecast["forecast"].mean() == pytest.approx(daily, rel=0.3)


def test_several_targets_become_series():
    wide = _sales().pivot(index="Date", columns="Store", values="Sales")
    result = _run(wide.reset_index(), target=["north", "south"])
    assert list(result.forecast)[:2] == ["column", "Date"]
    assert result.forecast["column"].nunique() == 2


def test_mostly_zero_sales_stay_above_zero():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=200),
            "units": rng.poisson(0.2, 200),
        }
    )
    result = auto(data, 7, quality="fast", pretrained=False)
    assert "croston_sba" in result.settings.models
    assert (result.forecast[["forecast", "low"]] >= 0).all(axis=None)


def test_short_history_says_what_is_possible():
    with pytest.raises(ValueError, match="horizon of at most 6"):
        _run(_sales(stores=("a",), days=20), 28)


@pytest.mark.parametrize("horizon", [1, 3])
def test_the_shortest_histories_say_how_much_is_needed(horizon):
    message = "4 periods .* At least 5 are needed, even for a horizon of 1"
    with pytest.raises(ValueError, match=message):
        _run(_sales(stores=("a",), days=4), horizon)
    assert len(_run(_sales(stores=("a",), days=5), 1).forecast) == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"quality": "great"}, "quality accepts"),
        ({"change": {"levle": 0.9}}, r"Unknown settings \['levle'\]"),
        ({"change": {"max_gap": None}}, "max_gap cannot be None. Most missing"),
        ({"change": {"windows": "5"}}, "windows cannot be '5'. Past dates"),
        ({"change": {"level": "high"}}, "level cannot be"),
    ],
)
def test_wrong_options(options, message):
    with pytest.raises(ValueError, match=message):
        auto(_sales(), 7, pretrained=False, **options)


def _shelf(days=210):
    """Sales of two items that sell out before every second delivery."""
    rng = np.random.default_rng(0)
    parts = []
    for item, level in {"bread": 20, "milk": 40}.items():
        wanted = rng.poisson(level * (1 + 0.3 * (np.arange(days) % 7 == 5)))
        left, sold = [], []
        stock = 0
        for day, units in enumerate(wanted):
            stock = 5 * level if day % 5 == 0 else stock
            sold.append(min(units, stock))
            stock -= sold[-1]
            left.append(stock)
        parts.append(
            pd.DataFrame(
                {
                    "Day": pd.date_range("2026-01-01", periods=days),
                    "Item": item,
                    "Units sold": sold,
                    "On hand": left,
                    "wanted": wanted,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_sold_out_days_are_found_and_reported():
    data = _shelf()
    wanted = data.pop("wanted")
    result = _run(data)
    plain = _run(data, change={"stock": None})

    assert result.settings.stock == "On hand"
    assert "Days that sold out: On hand" in str(result)
    assert "On hand: used only to find days that sold out" in str(result)
    assert plain.settings.stock is None
    assert "sold out" not in str(plain)
    truth = wanted.mean()
    close = abs(result.forecast["forecast"].mean() - truth)
    assert close < abs(plain.forecast["forecast"].mean() - truth)
    again = advanced(data, result.settings, progress=False)
    pd.testing.assert_frame_equal(again.forecast, result.forecast)


def test_many_series_say_that_slower_models_are_left_out(monkeypatch):
    monkeypatch.setattr(_auto_plan, "_MANY", 1)
    change = {**_QUICK, "windows": 1, "calibration_windows": 0}
    change.pop("preset")
    found = auto(
        _sales(days=60), 7, pretrained=False, change=change, progress=False
    )
    assert found.settings.preset == "fast"
    assert "Slower models: a search for each of 2 series" in str(found)


def test_report_never_breaks_a_path():
    folder = "a-long-folder-name/" * 6
    step = _auto_report.saved(_run(_sales(days=60)), folder)
    lines = _auto_report._wrap(step)  # pylint: disable=protected-access
    assert any(f"{folder}forecast.csv" in line for line in lines)
    assert any(f"{folder}settings.json" in line for line in lines)


def test_report_and_folder(tmp_path):
    result = _run(_sales(), change={"trust": "quick"})
    text = str(result)
    assert text.startswith("Sales, 2026-05-01 to 2026-05-07, 2 series")
    assert "less than repeating last week" in text
    folder = result.save(tmp_path / "run")
    assert {path.name for path in folder.iterdir()} == {
        "forecast.csv",
        "report.txt",
        "settings.json",
        "changes.csv",
        "decisions.csv",
        "model.falak",
    }
    assert "Trust report" in (folder / "report.txt").read_text("utf-8")
    assert Settings.load(folder / "settings.json") == result.settings
    loaded = Predictor.load(folder / "model.falak")
    np.testing.assert_allclose(
        loaded.predict()["prediction"], result.forecast["forecast"]
    )


def test_saving_never_replaces_a_file(tmp_path, monkeypatch):
    result = _run(_sales())
    make = pathlib.Path.mkdir

    def planted(folder, **options):
        """Puts a file or a link in the folder before it can be filled."""
        make(folder, **options)
        (folder / folder.name).write_text("mine", encoding="utf-8")

    monkeypatch.setattr(pathlib.Path, "mkdir", planted)
    for name in ("forecast.csv", "changes.csv", "report.txt"):
        with pytest.raises(FileExistsError):
            result.save(tmp_path / name)
        text = (tmp_path / name / name).read_text(encoding="utf-8")
        assert text == "mine"


def _command(*args, cwd):
    return subprocess.run(
        [sys.executable, "-m", "falak_ml", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_commands(tmp_path):
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    quick = [f"--set={k}={json.dumps(value)}" for k, value in _QUICK.items()]
    args = ("--horizon", "1 week", "--quality", "fast", *quick)
    first = _command("auto", "sales.csv", *args, cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    assert "sales-forecast/forecast.csv" in first.stdout.replace("\\", "/")
    # A second run must not train before it finds the old folder.
    again = _command("auto", "sales.csv", *args, cwd=tmp_path)
    assert again.returncode == 2
    assert "already exists" in again.stderr
    settings = "sales-forecast/settings.json"
    options = ("--output", "mine", "--set", "level=0.5")
    mine = _command("advanced", "sales.csv", settings, *options, cwd=tmp_path)
    assert mine.returncode == 0, mine.stderr
    wide = pd.read_csv(tmp_path / "sales-forecast" / "forecast.csv")
    slim = pd.read_csv(tmp_path / "mine" / "forecast.csv")
    np.testing.assert_allclose(wide["forecast"], slim["forecast"])
    assert (slim["high"] <= wide["high"]).all()


@pytest.mark.parametrize(
    ("options", "kept"), [((), False), (("--no-pretrained",), True)]
)
def test_command_can_leave_out_pretrained_models(
    options, kept, tmp_path, monkeypatch
):
    # Only pretrained models have no use for series that stopped.
    monkeypatch.setattr(_pretrained_presets, "available", lambda: True)
    data = _sales()
    ended = data["Store"].eq("south") & data["Date"].gt("2026-03-15")
    data[~ended].to_csv(tmp_path / "sales.csv", index=False)
    quick = [f"--set={k}={json.dumps(value)}" for k, value in _QUICK.items()]
    folder = tmp_path / "run"
    args = ["auto", str(tmp_path / "sales.csv"), "--horizon", "7", *quick]
    args += ["--output", str(folder), *options]
    auto_command.execute(_arguments.build_parser(None).parse_args(args))
    assert Settings.load(folder / "settings.json").keep_ended is kept


def test_command_needs_a_name_and_a_value(tmp_path):
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    result = _command(
        "auto", "sales.csv", "--horizon", "7", "--set", "level", cwd=tmp_path
    )
    assert result.returncode == 2
    assert "NAME=VALUE" in result.stderr
