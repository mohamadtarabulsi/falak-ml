# SPDX-License-Identifier: SUL-1.0
"""Checks of past forecasts, and the judgement before a new one."""

import itertools
import pathlib
import shutil

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _judgement
from falak_ml.assistant import _past
from tests import assistant_work as work

RANGES = "Ranges hold as often as they claim"


@pytest.fixture(name="run", scope="module")
def fixture_run(tmp_path_factory):
    """The folder of a saved forecast for the week after 120 days."""
    folder = tmp_path_factory.mktemp("shop")
    found = work.forecast(folder, work.sales())
    return pathlib.Path(found["from_file"]["folder"])


def _file(folder, name, table):
    """Writes a table, unless it is a file already."""
    if isinstance(table, pd.DataFrame):
        table.to_csv(folder / name, index=False)
        return str(folder / name)
    return table and str(table)


def _check(folder, forecasts, actuals=None, settings=None, **given):
    """Asks for a check and returns the answer with the saved rows."""
    folder.mkdir(exist_ok=True)
    chosen = dict.fromkeys(["combine", "freq", "ahead", "level"])
    sheets = {
        name: given.pop(name, None) for name in ("sheet", "actuals_sheet")
    }
    chosen |= {name: given.pop(name) for name in list(given) if name in chosen}
    answer = _past.check(
        _file(folder, "forecasts.csv", forecasts),
        _file(folder, "actuals.csv", actuals),
        settings and str(settings),
        columns=given or None,
        options=chosen,
        **sheets,
        folder=str(folder / "check"),
        said=work.silent,
    )
    saved = pathlib.Path(answer["from_file"]["folder"])
    named = " ".join([*answer["files"], *answer["files"].values()])
    assert all(path.name in named for path in saved.iterdir())
    table = pd.read_csv(saved / "rows.csv", parse_dates=["ds"])
    return answer, table


def test_a_forecast_is_checked_against_later_values(run, tmp_path):
    later = work.sales(120, ahead=5)
    answer, table = _check(
        tmp_path, run / "forecast.csv", later, run / "settings.json"
    )
    report = answer["from_file"]["report"]
    assert "Compared 10 forecasts of 2 items" in report
    assert "from 2026-05-01 to 2026-05-05" in report
    assert "Left out 4 forecasts without an actual value" in report
    truth = later[later["Date"] >= "2026-05-01"].set_index(["Store", "Date"])
    keys = list(zip(table["item"], table["ds"]))
    assert np.allclose(table["actual"], [truth.loc[k, "Sales"] for k in keys])
    past = later.set_index(["Store", "Date"])["Sales"]
    last = [past[item, pd.Timestamp("2026-04-30")] for item, _ in keys]
    week = [past[item, day - pd.Timedelta(7, "D")] for item, day in keys]
    assert np.allclose(table["last"], last)
    assert np.allclose(table["season"], week)
    assert sorted(set(table["ahead"])) == [1, 2, 3, 4, 5]
    assert {row[1] for row in answer["from_file"]["by_item"]["rows"]} == {
        "north",
        "south",
    }
    assert "next" not in answer
    with pytest.raises(ValueError, match="knows combine, level of its own"):
        _check(
            tmp_path,
            run / "forecast.csv",
            later,
            run / "settings.json",
            combine="sum",
            level=0.8,
        )


def test_the_ranges_of_a_forecast_are_judged_by_its_settings(run, tmp_path):
    table = pd.read_csv(run / "forecast.csv", parse_dates=["Date"])
    real = table[["Store", "Date"]].assign(Sales=table["high"] + 1)
    answer, _ = _check(
        tmp_path,
        run / "forecast.csv",
        pd.concat([work.sales(), real]),
        run / "settings.json",
    )
    checks = pd.read_csv(tmp_path / "check" / "checks.csv")
    found = checks.set_index("check").loc[RANGES, "finding"]
    assert "0%" in found and "80%" in found
    assert RANGES in answer["from_file"]["report"]


def test_real_values_can_have_other_names_than_the_forecast(run, tmp_path):
    later = work.sales(120, ahead=7)
    names = {"Date": "Day", "Store": "Shop", "Sales": "Sold"}
    first = _check(tmp_path, run / "forecast.csv", later, run / "settings.json")
    again = _check(
        tmp_path,
        run / "forecast.csv",
        later.rename(columns=names),
        run / "settings.json",
        date="day",
        item=["Shop"],
        actual="Sold",
    )
    pd.testing.assert_frame_equal(first[1], again[1])
    assert "'Sold' as actual" in again[0]["from_file"]["report"]
    later["Region"] = "west"
    for message, given in (
        ("knows the column 'forecast'", {"forecast": "low"}),
        ("Both need the same ones", {"item": ["Store", "Region"]}),
    ):
        with pytest.raises(ValueError, match=message):
            _check(
                tmp_path,
                run / "forecast.csv",
                later,
                run / "settings.json",
                **given,
            )


def test_the_columns_that_were_renamed_are_asked_for(run, tmp_path):
    later = work.sales(120, ahead=7)
    names = {"Date": "Datum", "Store": "Ort", "Sales": "Umsatz"}
    files = tmp_path, run / "forecast.csv", later.rename(columns=names)
    with pytest.raises(ValueError) as wrong:
        _check(*files, run / "settings.json")
    for text in (
        "no column 'Date' (date), 'Sales' (actual), 'Store' (item)",
        "['Datum', ",
        'columns={"date": "...", "actual": "...", "item": "..."}',
    ):
        assert text in str(wrong.value)
    with pytest.raises(ValueError) as wrong:
        _check(*files, run / "settings.json", date="Datum", item="Ort")
    assert 'columns={"actual": "..."}' in str(wrong.value)


def test_single_sales_are_added_up_like_before_the_forecast(tmp_path):
    """Real values come as orders, and one typo is not repaired."""
    orders = work.sales(60, ahead=7, stores=("north",)).drop(columns="Store")
    orders = pd.concat([orders, orders], ignore_index=True)
    orders["Order"] = np.arange(len(orders))
    found = work.forecast(
        tmp_path,
        orders[orders["Date"] < "2026-03-02"],
        target="Sales",
        changes={**work.QUICK, "combine": "sum"},
    )
    run = pathlib.Path(found["from_file"]["folder"])
    orders.loc[orders["Date"] == "2026-03-04", "Sales"] = 5000.0
    _, table = _check(
        tmp_path, run / "forecast.csv", orders, run / "settings.json"
    )
    days = orders.groupby("Date")["Sales"].sum()
    assert np.allclose(table["actual"], days[table["ds"]])
    assert len(table) == 7 and table["actual"].max() == 10_000


def _made(count=40, *, high=1.0, shift=0.0):
    """Forecasts of any program beside the real values."""
    actual = 100 + np.arange(count) % 5.0
    return pd.DataFrame(
        {
            "Week": pd.date_range("2025-01-05", periods=count, freq="W"),
            "Predicted": actual + shift,
            "Lower": actual + shift - high,
            "Upper": actual + shift + high,
            "Actual": actual,
        }
    )


def test_forecasts_of_other_programs_are_read_by_their_names(tmp_path):
    answer, table = _check(tmp_path, _made(shift=3.0), level=0.8)
    report = answer["from_file"]["report"]
    assert "off by 3" in report and "too high by 3" in report
    assert "held 0%" in report.replace("They ", "")
    assert table["error"].eq(3).all()
    misses = answer["from_file"]["largest_misses"]
    assert misses["columns"] == ["item", "ds", "forecast", "actual", "error"]
    assert len(misses["rows"]) == 5 and "note" not in misses
    assert "by_item" not in answer["from_file"]


def test_named_columns_go_before_the_obvious_ones(tmp_path):
    table = _made(shift=4.0).assign(Budget=90.0, Team=101.0)
    answer, rows = _check(
        tmp_path, table, actual="budget", forecast=["predicted", "Team"]
    )
    ranked = answer["from_file"]["forecasters"]["rows"]
    assert [row[0] for row in ranked] == ["Team", "Predicted"]
    assert rows["actual"].eq(90).all()
    misses = answer["from_file"]["largest_misses"]
    assert misses["columns"][0] == "model"


def test_a_log_with_several_forecasts_of_each_day(tmp_path):
    days = pd.date_range("2025-03-03", periods=60)
    real = pd.Series(100.0 + np.arange(60) % 7)
    log = pd.concat(
        pd.DataFrame(
            {
                "Made on": days - pd.Timedelta(7 * weeks, "D"),
                "Date": days,
                "Store": store,
                "Forecast": size * real + 5 * weeks,
                "Actual sales": size * real,
            }
        )
        for weeks, (size, store) in itertools.product(
            (1, 2), ((1, "a"), (3, "b"))
        )
    )
    answer, table = _check(tmp_path, log.sample(frac=1, random_state=1))
    assert len(table) == 240
    assert (table["error"] == 5 * (table["ahead"] - 1) / 7).all()
    assert "Compared 240 forecasts of 2 items" in answer["from_file"]["report"]


def test_daily_sales_meet_weekly_forecasts(tmp_path):
    days = pd.date_range("2025-01-06", periods=140)
    sales = pd.DataFrame({"Date": days, "Sales": 10.0})
    weeks = pd.date_range("2025-04-07", periods=4, freq="W-MON")
    plan = pd.DataFrame({"Week": weeks, "Plan": 77.0})
    with pytest.raises(ValueError, match='combine="sum"'):
        _check(tmp_path, plan, sales)
    assert not (tmp_path / "check").exists()
    _, table = _check(tmp_path, plan, sales, combine="sum", forecast="plan")
    assert table["actual"].eq(70).all() and table["error"].eq(7).all()
    # Each forecast can also be for the one day of its date.
    _, table = _check(tmp_path, plan, sales, freq="D")
    assert table["actual"].eq(10).all() and len(table) == 4


def test_a_check_names_what_it_needs(tmp_path):
    made = _made()
    with pytest.raises(ValueError, match="which column holds the forecast"):
        _check(tmp_path, made[["Week", "Actual"]])
    old = made[["Week", "Actual"]].assign(
        Week=made["Week"] - pd.Timedelta(364 * 3, "D")
    )
    with pytest.raises(ValueError, match="end on 2022-10-09, before the first"):
        _check(tmp_path, made, old)
    with pytest.raises(ValueError, match="No column 'Gone'"):
        _check(tmp_path, made, actual="Gone")


def test_dates_with_the_day_first_meet_the_forecast(run, tmp_path):
    later = work.sales(120, ahead=7)
    new = later[later["Date"] >= "2026-05-01"]
    for table in (later, new):
        table = table.assign(Date=table["Date"].dt.strftime("%d/%m/%Y"))
        answer, rows = _check(
            tmp_path / str(len(table)),
            run / "forecast.csv",
            table,
            run / "settings.json",
        )
        assert len(rows) == 14
        truth = new.sort_values(["Store", "Date"])["Sales"]
        assert sorted(rows["actual"]) == sorted(truth)
    text = "Read 07/05/2026 in Date as 2026-05-07"
    assert text in answer["from_file"]["report"]


def test_weeks_that_the_real_values_cover_in_part_are_left_out(tmp_path):
    days = work.sales(133, ahead=14)
    # Weeks end on Sunday, and the forecast starts on Monday, 11 May.
    history = days[days["Date"] < "2026-05-11"]
    changes = {**work.QUICK, "freq": "W", "combine": "sum"}
    found = work.forecast(tmp_path, history, changes=changes)
    run = pathlib.Path(found["from_file"]["folder"])
    truth = days[days["Date"].between("2026-05-11", "2026-05-17")]
    truth = truth.groupby("Store")["Sales"].sum()
    # A table can start with the last days of the week before.
    for first in ("2026-01-01", "2026-05-08"):
        table = days[days["Date"] >= first]
        answer, rows = _check(
            tmp_path / first, run / "forecast.csv", table, run / "settings.json"
        )
        assert np.allclose(rows.set_index("item")["actual"], truth)
        text = "The week 2026-05-17 runs from 2026-05-11 to 2026-05-17"
        assert text in answer["from_file"]["report"]
    for first, last in (("2026-05-01", "05-16"), ("2026-05-12", "05-17")):
        table = days[days["Date"].between(first, f"2026-{last}")]
        with pytest.raises(ValueError, match="no week of the forecasts in f"):
            _check(
                tmp_path / last,
                run / "forecast.csv",
                table,
                run / "settings.json",
            )


def test_every_series_is_forecast_from_the_last_common_date(run, tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(run, folder)
    table = pd.read_csv(folder / "forecast.csv")
    closed = (table["Store"] == "north") & (table["Date"] == "2026-05-01")
    table[~closed].to_csv(folder / "forecast.csv", index=False)
    later = work.sales(120, ahead=7)
    _, rows = _check(
        tmp_path, folder / "forecast.csv", later, folder / "settings.json"
    )
    assert set(rows["origin"]) == {"2026-05-01"}
    assert rows.groupby("item")["ahead"].min().to_dict() == {
        "north": 2,
        "south": 1,
    }
    # The table alone does not say when the forecast was made.
    answer, _ = _check(tmp_path / "alone", folder / "forecast.csv", later)
    assert "Pass the folder of that forecast" in answer["next"]


def test_forecasts_and_real_values_can_be_on_sheets(tmp_path):
    days = work.sales(60)
    book, sales = tmp_path / "plans.xlsx", tmp_path / "sales.csv"
    with pd.ExcelWriter(book) as writer:
        for name, factor in (("Lena", 1.5), ("Omar", 1.0)):
            plan = days.assign(Plan=days["Sales"] * factor)
            plan = plan.drop(columns="Sales").tail(20)
            plan.to_excel(writer, sheet_name=name, index=False)
        days.to_excel(writer, sheet_name="Sales", index=False)
    days.to_csv(sales, index=False)
    for name, factor in (("Lena", 1.5), ("omar", 1.0)):
        for real, sheet in ((sales, None), (book, "Sales"), (None, "Sales")):
            _, rows = _check(
                tmp_path / f"{name} {real and real.suffix}",
                book,
                real,
                sheet=name,
                actuals_sheet=sheet,
            )
            assert np.allclose(rows["forecast"], factor * rows["actual"])


def _judge(folder, frame, horizon="2 weeks", **options):
    given = {"target": None, "date": None, "series": None}
    source = _file(folder, "table.csv", frame)
    answer = _judgement.judge(
        source,
        horizon,
        **{**given, **options},
        sheet=None,
        said=work.silent,
    )
    return answer["from_file"]


def test_a_table_is_judged_before_training(tmp_path):
    frame = work.sales(200)
    walk = np.random.default_rng(0).normal(size=200).cumsum()
    frame["Rate"] = np.tile(walk, 2) + 50
    found = _judge(tmp_path, frame, target="sales", series=["store"])
    assert found["report"].startswith("Yes")
    table = found["by_series"]
    assert table["columns"][:2] == ["series", "verdict"]
    assert [row[:2] for row in table["rows"]] == [
        ["north", "yes"],
        ["south", "yes"],
    ]
    hard = _judge(tmp_path, frame, target="Rate", series=["Store"])
    assert not hard["report"].startswith("Yes")
    short = _judge(tmp_path, frame[:12], "8 weeks", target="Sales")
    assert short["report"].startswith("Too little history")
