# SPDX-License-Identifier: SUL-1.0
"""Column detection for tables with any names."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _auto_table
from falak_ml.forecast import _column_roles as roles
from falak_ml.forecast import _messy_text


def _table(**columns):
    size = 40
    base = {
        "Order Date": pd.date_range("2026-01-01", periods=size),
        "Units Sold": np.arange(size) % 7,
        "Unit Price": np.linspace(1, 2, size),
    }
    return pd.DataFrame({**base, **columns})


def _panel():
    parts = [
        _table(Store=store, SKU=sku)
        for store in ("north", "south")
        for sku in ("007", "008")
    ]
    return pd.concat(parts, ignore_index=True)


def test_names_tell_the_date_and_the_target():
    found = roles.find(_table())
    assert (found.date, found.target) == ("Order Date", "Units Sold")
    assert not found.series
    assert found.reasons["series"] == "every date appears once"


def test_series_needs_every_column_that_separates_rows():
    found = roles.find(_panel())
    assert sorted(found.series) == ["SKU", "Store"]


def test_repeated_rows_do_not_ask_for_a_series():
    frame = pd.concat([_table(), _table()], ignore_index=True)
    assert not roles.find(frame).series


def test_choices_of_the_user_win():
    found = roles.find(_panel(), target="Unit Price", series=[])
    assert (found.target, found.series) == ("Unit Price", [])
    assert found.reasons["target"] == "you chose it"


def test_year_and_month_columns():
    frame = pd.DataFrame(
        {
            "Year": np.repeat([2024, 2025], 12),
            "Month": [*range(1, 13)] * 2,
            "Passengers": range(24),
        }
    )
    assert roles.find(frame).date == ["Year", "Month"]


def test_whole_numbers_can_count_periods():
    frame = pd.DataFrame({"time": range(30), "load": np.arange(30) / 7})
    found = roles.find(frame)
    assert (found.date, found.target) == ("time", "load")


def test_order_numbers_are_no_target():
    frame = _table(order_id=range(40)).drop(columns="Unit Price")
    assert roles.find(frame).target == "Units Sold"


def test_a_store_number_is_no_target():
    frame = _table(store=[7, 8] * 20).drop(columns="Unit Price")
    assert roles.find(frame).target == "Units Sold"


@pytest.mark.parametrize("clock", [False, True])
def test_a_list_without_amounts_counts_its_rows(clock):
    rng = np.random.default_rng(0)
    count = rng.poisson(3, 60)
    count[0] = count[-1] = 2
    days = pd.date_range("2025-01-01", periods=60).repeat(count)
    if clock:
        days += pd.to_timedelta(rng.integers(0, 86_400, len(days)), unit="s")
    frame = pd.DataFrame({"Opened": days, "Ticket ID": range(len(days))})
    plan = _auto_plan.Plan(fixed={})
    clean, _ = _auto_plan.rows(plan, frame)

    assert plan.values["target"] == roles.COUNT
    np.testing.assert_array_equal(clean.data["y"], count)


def test_numbers_as_text_count_as_numbers():
    frame = _table().astype({"Units Sold": str})
    assert roles.find(frame).target == "Units Sold"


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (_table().drop(columns="Order Date"), "pass date="),
        (
            _table().rename(columns={"Units Sold": "a", "Unit Price": "b"}),
            r"target=\['a', 'b'\] to forecast each",
        ),
        (_table()[["Order Date"]].assign(note="x"), "No column of numbers"),
    ],
)
def test_unclear_tables_say_what_to_pass(frame, message):
    with pytest.raises(ValueError, match=message):
        roles.find(frame)


def test_unknown_column():
    with pytest.raises(ValueError, match="No column 'sales'"):
        roles.find(_table(), target="sales")


@pytest.mark.parametrize(
    ("name", "values", "found"),
    [
        ("On hand", [3, 0, 2], True),
        ("stock_qty", ["1,200", "0", "40"], True),
        ("InStock", ["yes", "no", "yes"], True),
        ("inventory level", [3.5, 0.0, None], True),
        ("On hand", [3, 1, 2], False),
        ("Stock", ["AAPL", "MSFT", "AAPL"], False),
        ("StockCode", [0, 1, 2], False),
        ("out of stock", ["yes", "no", "yes"], False),
        ("stock price", [3, 0, 2], False),
    ],
)
def test_only_a_clear_stock_column_counts(name, values, found):
    frame = pd.DataFrame({"note": ["a", "b", "c"], name: values})
    assert roles.stock(frame) == (name if found else None)


def test_units_left_are_not_the_target():
    days = pd.date_range("2026-01-01", periods=20)
    frame = pd.DataFrame({"day": days, "bread": 5, "stock": [0, 4] * 10})
    assert roles.find(frame).target == "bread"


@pytest.mark.parametrize("blank", [None, np.nan, pd.NA])
def test_loose_numbers_count_as_numbers(blank):
    """Databases and files with blanks give columns without a type."""
    frame = _table(Note=None).astype(object)
    frame.loc[35:, "Units Sold"] = blank
    found = roles.find(frame)
    assert (found.date, found.target) == ("Order Date", "Units Sold")
    frame.loc[3, "Unit Price"] = blank
    names = {"Order Date": "ds", "Units Sold": "y"}
    clean = forecast.clean_data(frame, columns=names)
    price = pd.to_numeric(frame["Unit Price"], errors="coerce")
    assert clean.data["Unit Price"].tolist()[4:] == price.tolist()[4:]
    assert np.isnan(clean.data["Unit Price"][3])


@pytest.mark.parametrize("kind", ["Int64", object, str])
@pytest.mark.parametrize("first", [101, 1234567890123456780])
def test_store_numbers_stay_labels(kind, first):
    """A blank or many digits must not add up different stores."""
    days = pd.date_range("2026-01-01", periods=20)
    frame = pd.DataFrame(
        {
            "Date": np.tile(days, 3),
            "Store": pd.Series(np.repeat(range(first, first + 3), 20)),
            "Units": range(60),
        }
    )
    assert roles.find(frame).series == ["Store"]
    frame = frame.astype({"Store": kind})
    frame.loc[7, "Store"] = "" if kind is str else None
    assert roles.find(frame).series == ["Store"]


def test_numbers_too_large_for_integers_stay():
    values = pd.Series([1e19, None])
    assert _messy_text.whole(values) is values


def test_durations_are_no_target():
    """Excel cells such as 8:30 hold a duration, which text files write out."""
    frame = _table(Open=pd.to_timedelta(range(40), unit="min"))
    frame = frame.drop(columns="Unit Price").rename(columns={"Units Sold": "a"})
    assert roles.find(frame).target == "a"


def test_columns_without_entries_are_no_target():
    frame = _table(Left=None, Right="", Unit=np.nan)
    frame = frame.drop(columns="Unit Price").rename(columns={"Units Sold": "a"})
    assert roles.find(frame).target == "a"


def test_only_labels_are_reported_when_orders_are_combined():
    """A price is an amount and a store number is none, in every format."""
    days = pd.date_range("2026-01-01", periods=20)
    frame = pd.DataFrame(
        {
            "Date": np.repeat(days, 2),
            "Units": range(40),
            "Price": np.arange(40) / 8,
            "Shop": ["a", "b"] * 20,
            "Store ID": [7, 8] * 20,
            "Store visitors": range(5, 45),
            "Line": [3, 4] * 20,
            "Boxes": [2, 2, 2, 3] * 10,
        }
    )
    for table in (frame, frame.astype(object), frame.astype(str)):
        table = _auto_table.shape(table, "Date", "Units", [])[0]
        labels = ["Shop", "Store ID", "Line"]
        assert _auto_table.mixed(table, "D") == labels
        twice = pd.concat([table, table])
        assert _auto_table.mixed(twice, "D") == labels
        weeks = table.assign(ds=np.repeat(range(20), 2), Region="north")
        assert _auto_table.mixed(weeks, 1) == labels
        # Two orders of each store on a day still belong to two stores.
        orders = pd.concat([table, table.assign(y=1)])
        assert _auto_table.mixed(orders, "D") == ["Shop", "Store ID"]


def _shop(days=100, ahead=7):
    """Sales that a promotion raises and a price above 5 lowers."""
    rng = np.random.default_rng(0)
    parts = []
    for store, size in (("007", 200), ("008", 400)):
        dates = pd.date_range("2026-01-01", periods=days + ahead)
        promo = (rng.random(len(dates)) < 0.2).astype(int)
        price = (4 + 2 * rng.random(len(dates))).round(2)
        sales = (
            size + 90 * promo - 60 * (price - 5) + 30 * (dates.day_of_week > 4)
        )
        part = {"Date": dates, "Store": store, "Sales": sales.round()}
        part = pd.DataFrame({**part, "Promotion": promo, "Price": price})
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    truth = frame.loc[frame["Date"] >= dates[days], "Sales"].to_numpy()
    whole = {"Sales": "Int64", "Promotion": "Int64"}
    frame = frame.astype(whole).sort_values("Date", kind="stable")
    frame.loc[frame["Date"] >= dates[days], "Sales"] = pd.NA
    frame.loc[50, "Promotion"] = pd.NA
    return frame, truth


def _saved(frame, path):
    """Writes the table the way pandas does by default."""
    if path.suffix == ".json":
        text = frame.assign(Date=frame["Date"].astype(str))
        text.to_json(path, orient="records")
    else:
        kind = {".csv": "csv", ".xlsx": "excel", ".parquet": "parquet"}
        getattr(frame, f"to_{kind[path.suffix]}")(path, index=False)
    return path


def _auto(source, **options):
    change = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}
    return forecast.auto(
        source, 7, quality="fast", pretrained=False, change=change, **options
    )


@pytest.fixture(name="plain", scope="module")
def fixture_plain(tmp_path_factory):
    """The answer for a text file, which is right."""
    frame, truth = _shop()
    folder = tmp_path_factory.mktemp("shop")
    result = _auto(_saved(frame, folder / "shop.csv"))
    assert result.settings.target == "Sales"
    assert result.settings.known == ["Promotion", "Price"]
    np.testing.assert_allclose(result.forecast["forecast"], truth, rtol=0.02)
    return result


@pytest.mark.parametrize(
    ("suffix", "library"),
    [("xlsx", "openpyxl"), ("json", "json"), ("parquet", "pyarrow")],
)
def test_every_format_gives_the_same_answer(tmp_path, plain, suffix, library):
    pytest.importorskip(library)
    result = _auto(_saved(_shop()[0], tmp_path / f"shop.{suffix}"))
    assert result.settings == plain.settings
    assert result.notes == plain.notes
    pd.testing.assert_frame_equal(result.choices, plain.choices)
    pd.testing.assert_frame_equal(result.forecast, plain.forecast)
    pd.testing.assert_frame_equal(
        result.clean.data, plain.clean.data, check_dtype=False
    )
    # Typed columns don't have to say that they were read as numbers.
    said, expected = (
        [line for line in str(each).splitlines() if "Read " not in line]
        for each in (result, plain)
    )
    assert said == expected


def _monthly(**columns):
    """Sales of 42 months that follow the calendar exactly."""
    dates = pd.date_range("2023-01-01", periods=42, freq="MS")
    sales = 1000 + 100 * (dates.month % 4)
    return pd.DataFrame({"Month": dates, "Sales": sales, **columns})


def _with_rows(frame, *rows, at=42):
    """Puts rows into a table, as people do in a spreadsheet."""
    added = pd.DataFrame(rows, columns=frame.columns, dtype=object)
    parts = [frame[:at].astype(object), added, frame[at:].astype(object)]
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize(
    ("blank", "form", "at"),
    [
        ("", "%Y-%m-%d", 42),
        ("", "%d/%m/%Y", 3),
        (" ", "%d/%m/%Y", 42),
        (None, "%d/%m/%Y", 42),
        (None, "%Y-%m-%d", 3),
    ],
)
def test_rows_without_any_entry_do_not_count(blank, form, at):
    full = _monthly(Shop=7)
    full["Month"] = full["Month"].dt.strftime(form)
    frame = _with_rows(full, *[[blank] * 3] * 2, at=at)
    before = frame.copy(deep=True)
    found = roles.find(frame)
    assert (found.date, found.target, found.series) == ("Month", "Sales", [])
    choice = ("Month", "Sales", ["Shop"])
    table, names = _auto_table.shape(frame, *choice)
    assert len(table) == len(frame)
    assert names.labels["Shop"].tolist() == [7]
    freq = _auto_table.periods(table, None)
    assert freq is None
    assert not _auto_table.repeated(table, "MS")
    assert not _auto_table.mixed(table, "MS")
    clean = forecast.clean_data(table)
    expected = forecast.clean_data(_auto_table.shape(full, *choice)[0])
    pd.testing.assert_frame_equal(clean.data, expected.data)
    assert clean.changes.empty and clean.notes == expected.notes
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("kind", [float, str])
def test_blank_rows_leave_whole_numbers_whole(kind):
    """A blank cell makes pandas store and write 1 as 1.0."""
    frame = pd.DataFrame(
        {
            "Week": [*range(30)] * 2,
            "Store": np.repeat([1, 2], 30),
            "Sales": np.arange(60) % 5 + 0.5,
        }
    )
    week = frame["Week"].astype(float).astype(kind)
    frame = frame.assign(Week=week).reindex(range(150))
    found = roles.find(frame)
    assert (found.date, found.series) == ("Week", ["Store"])
    table, names = _auto_table.shape(frame, "Week", "Sales", ["Store"])
    assert names.labels["Store"].astype(str).tolist() == ["1", "2"]
    clean = forecast.clean_data(table)
    assert clean.freq == 1
    assert clean.data["ds"].tolist() == [*range(30)] * 2
    assert clean.data["unique_id"].unique().tolist() == ["1", "2"]


@pytest.mark.parametrize("cells", [[], ["", None], [" ", "n/a"]])
def test_tables_without_rows(cells):
    with pytest.raises(ValueError, match="The table has no rows"):
        roles.find(pd.DataFrame({"Date": cells, "Sales": cells}))


def test_dates_without_separators_are_noted():
    """Digits could mean something else, so the report says how they read."""
    days = pd.date_range("2025-01-01", periods=30).strftime("%Y%m%d")
    frame = pd.DataFrame({"ds": [*days, None], "y": [*range(30), None]})
    clean = forecast.clean_data(frame)
    assert clean.data["ds"].iloc[-1] == pd.Timestamp("2025-01-30")
    assert clean.notes == ("Read 20250130 in ds as 2025-01-30",)


def test_blank_rows_change_no_forecast(plain):
    frame = _with_rows(_shop()[0], *[[None] * 5] * 3, at=60)
    pd.testing.assert_frame_equal(_auto(frame).forecast, plain.forecast)


def _error(frame, **options):
    """Returns what automatic mode says about a table that it cannot use."""
    with pytest.raises(ValueError) as caught:
        forecast.auto(frame, 3, pretrained=False, **options)
    return str(caught.value)


@pytest.mark.parametrize("form", [None, "%Y-%m-%d", "%m/%d/%Y", "%b %Y"])
@pytest.mark.parametrize("options", [{}, {"date": "Month"}])
def test_a_total_below_the_dates_is_named(form, options):
    frame = _monthly()
    if form:
        frame["Month"] = frame["Month"].dt.strftime(form)
    total = _with_rows(frame, [None, None], ["Total", 48_200])
    assert _error(total, **options) == (
        "Month holds 'Total' in row 44 below the header, where a date "
        "belongs. Delete such rows if they are totals or notes. Otherwise "
        "write their dates like the others"
    )
    blank = _with_rows(frame, [None, 48_200])
    assert "Month is blank in row 43 below" in _error(blank, **options)


def test_all_rows_without_a_date_are_counted():
    frame = _with_rows(_monthly(), ["Total 2023", 14_500], at=12)
    frame = _with_rows(frame, ["Source: the till\n" * 9, None], at=43)
    assert _error(frame).startswith(
        "Month holds 'Total 2023' in row 13 below the header and in 1 more, "
    )
    found = _error(frame[13:])
    assert "holds 'Source: the till Source: the till...' in row 31" in found
    frame = _monthly()
    frame.loc[[12, 25, 41], "Month"] = None
    assert "Month is blank in row 13 below the header and in 2 more" in _error(
        frame
    )


@pytest.mark.parametrize("gap", [None, "", "none", "later"])
@pytest.mark.parametrize("form", [None, "%Y-%m-%d", "%m/%d/%Y"])
def test_dates_with_gaps_are_not_the_calendar(gap, form):
    """The day an order left may be open. Another column has all dates."""
    frame = _monthly()
    left = frame["Month"] + pd.Timedelta(17, "D")
    if form:
        frame["Month"] = frame["Month"].dt.strftime(form)
        left = left.dt.strftime(form)
    left = left.astype(object).where(frame.index % 4 > 0, gap)
    frame.insert(0, "Ship Date", left)
    frame = frame.rename(columns={"Month": "Order Date"})
    assert roles.find(frame).date == "Order Date"
    year = pd.date_range("2023-01-01", periods=42, freq="MS")
    frame = frame.assign(Year=year.year, Month=year.month)
    found = roles.find(frame.drop(columns="Order Date"))
    assert found.date == ["Year", "Month"]
    weeks = frame[["Sales"]].assign(Week=range(42), Day=range(42))
    weeks.loc[::4, "Day"] = None
    assert roles.find(weeks).date == "Week"


@pytest.mark.parametrize("wrong", ["2024-02-30", "Total", None])
def test_a_wrong_date_is_not_replaced_by_another_column(wrong):
    """Weeks, months or other dates would give a different forecast."""
    days = pd.date_range("2024-01-01", periods=60)
    frame = pd.DataFrame(
        {"Updated": days[-1], "Date": days, "Sales": range(60)}
    )
    frame = frame.assign(Week=range(60), Year=days.year, Month=days.month)
    frame["Date"] = frame["Date"].astype(str).astype(object)
    frame.loc[40, "Date"] = wrong
    held = "is blank" if wrong is None else f"holds '{wrong}'"
    for left in (["Updated"], ["Week"], ["Year", "Month"]):
        table = frame[[*left, "Date", "Sales"]]
        assert f"Date {held} in row 41 below" in _error(table, target="Sales")


def test_merged_cells_are_named():
    """Excel keeps the date of merged cells in the first one only."""
    frame = _monthly().loc[lambda data: data.index.repeat(3)]
    frame["Month"] = frame["Month"].where(np.arange(126) % 3 == 0)
    assert "Month is blank in row 2 below the header and in 83 more" in _error(
        frame
    )


def test_dates_in_two_ways_are_explained():
    """Excel leaves 1/13/2024 as text where the day has to come first."""
    days = pd.date_range("2024-01-01", periods=60)
    typed = days.strftime("%m/%d/%Y").astype(object)
    cells = days.astype(object).where(days.day <= 12, typed)
    frame = pd.DataFrame({"Date": cells, "Sales": range(60)})
    assert _error(frame) == (
        "Date holds text such as '01/13/2024' in row 13 below the header and "
        "in 35 more, but real dates in the others. In Excel, turn the text "
        "into dates with Data, Text to Columns. Then check the other dates, as "
        "day and month may be swapped there"
    )
    total = pd.DataFrame({"Date": ["Total"], "Sales": [1_770]})
    message = _error(pd.concat([frame, total], ignore_index=True))
    assert "Date holds 'Total' in row 61 below the header" in message
    assert "Delete such rows" in message
    typed = typed.where(days.day <= 20, days.strftime("%d.%m.%Y"))
    message = _error(frame.assign(Date=typed))
    assert "written in different ways" in message


def test_a_total_below_years_and_months_is_named():
    frame = _monthly().assign(Year=lambda data: data["Month"].dt.year)
    frame["Month"] = frame["Month"].dt.month
    frame = _with_rows(frame, [None, 48_200, None])
    assert "Year is blank in row 43 below the header" in _error(frame)
    frame.loc[42, "Year"] = "Sum"
    assert "Year holds 'Sum' in row 43 below the header" in _error(frame)


@pytest.mark.parametrize("kind", [int, str])
def test_a_total_below_numbered_weeks_is_named(kind):
    frame = _monthly(Month=range(42)).astype({"Month": kind})
    frame = _with_rows(frame.rename(columns={"Month": "Week"}), ["Sum", 48_200])
    for options in ({}, {"date": "Week"}):
        assert "Week holds 'Sum' in row 43 below" in _error(frame, **options)
        blank = frame.replace("Sum", None)
        assert "Week is blank in row 43 below" in _error(blank, **options)


def test_words_in_place_of_dates_are_no_calendar():
    frame = _monthly(Month=[f"month {number}" for number in range(42)])
    assert "Cannot read dates such as 'month 0' in Month" in _error(
        frame, date="Month"
    )
    assert "No column holds dates" in _error(frame)
    frame.loc[5:, "Month"] = ""
    assert "Cannot read dates such as 'month 0'" in _error(frame, date="Month")
    empty = _monthly(Month=np.nan)
    assert "Month is blank in row 1 below" in _error(empty, date="Month")


@pytest.mark.parametrize(
    ("names", "options"),
    [
        (("", " "), {}),
        (("Unnamed: 1", "Unnamed: 2"), {"target": "Sales"}),
    ],
)
@pytest.mark.parametrize(
    "above",
    [
        [],
        [["Made in July", None, None]],
        [["Shop", "north", None], ["Made on", "2026-07-01", None]],
    ],
)
def test_a_title_above_the_header_is_named(names, above, options):
    frame = _monthly(Shop="north")[["Month", "Shop", "Sales"]]
    frame = _with_rows(frame, *above, [None] * 3, list(frame), at=0)
    frame.columns = ["Sales report", *names]
    assert _error(frame, **options) == (
        "The first row has to hold the column names, which are 'Month', "
        "'Shop', 'Sales'. Delete the rows above them"
    )


def test_a_long_header_below_a_title_is_cut():
    frame = _monthly(**{f"c{number}": 1 for number in range(6)}, z="")
    frame = _with_rows(frame, list(frame), at=0)
    frame.columns = ["Sales report", *(f"Unnamed: {n}" for n in range(1, 9))]
    assert "'Sales', 'c0', 'c1', 'c2' and 4 more. Delete the" in _error(frame)


def test_a_column_of_row_numbers_is_no_title():
    frame = _monthly()
    frame.insert(0, "Unnamed: 0", range(42))
    found = roles.find(frame, target="Sales")
    assert found.date == "Month"


def test_a_note_beside_the_table_is_no_title():
    frame = _monthly().astype(object)
    frame.insert(2, "Unnamed: 2", [None, "Average", 1150, *[None] * 39])
    found = roles.find(frame, target="Sales")
    assert found.date == "Month"
    frame = _with_rows(frame, [None, None, "Holidays"], at=3)
    assert "Month is blank in row 4 below" in _error(frame, target="Sales")


@pytest.mark.parametrize(
    "names",
    [
        ["Jan 2023", "Feb 2023", "Mar 2023"],
        ["2023-01-01 00:00:00", "2023-02-01 00:00:00", "2023-03-01 00:00:00"],
        ["2023", "2024", "2025"],
        ["January", "February", "March"],
        ["Mar", "Jun", "Sept"],
        pd.date_range("2023-01-01", periods=3, freq="MS"),
    ],
)
def test_one_column_per_period_is_explained(names):
    frame = pd.DataFrame([["Tea", 5, 7, 6], ["Cake", 9, 8, 7]])
    frame.columns = ["Product", *names]
    assert _error(frame).startswith(
        f"The table has one column per period, such as '{names[0]}' and "
        f"'{names[1]}'. A forecast needs one row per period"
    )
    dated = frame.assign(Launched=["2020-01-01", "2021-05-01"])
    assert "one column per period, such as" in _error(dated)


def test_a_table_without_dates_lists_its_columns():
    frame = pd.DataFrame({"Product": ["Tea", "Cake"], "Price": [2, 3]})
    frame["Left"] = None
    message = _error(frame)
    assert "No column holds dates such as 2025-01-31" in message
    assert "['Product', 'Price', 'Left']" in message


@pytest.mark.parametrize(
    ("kind", "blank"),
    [("Int64", pd.NA), (float, np.nan), (object, None), (str, "")],
)
def test_rows_without_a_store_belong_to_no_series(kind, blank):
    """Each file format has its own way to write a blank cell."""
    days = pd.date_range("2026-01-01", periods=20)
    frame = pd.DataFrame({"Date": np.tile(days, 2), "Sales": range(40)})
    frame["Store"] = pd.Series(np.repeat([7, 8], 20)).astype(kind)
    frame.loc[[3, 4], "Store"] = blank
    table, names = _auto_table.shape(frame, "Date", "Sales", ["Store"])
    clean = forecast.clean_data(table).data.dropna(subset="y")
    assert clean["unique_id"].value_counts().to_dict() == {"8": 20, "7": 18}
    assert names.notes == (
        "Left out row 4 below the header and 1 more, as Store is blank there",
    )
    frame.loc[:19, "Store"] = blank
    frame["Product"] = np.repeat(["Tea", "Cake"], 20)
    keys = ["Product", "Store"]
    names = _auto_table.shape(frame, "Date", "Sales", keys)[1]
    ids = ["Tea / no Store", "Cake / 8"]
    rows = pd.DataFrame({"unique_id": ids, "ds": days[:2]})
    store = names.restore(rows)["Store"]
    assert _messy_text.is_blank(store).tolist() == [True, False]


@pytest.mark.parametrize(
    "name",
    ["hour_of_day", "WeekOfYear", "days_since_order", "logins last week"],
)
def test_a_time_that_passed_is_no_calendar(name):
    """Whole numbers count periods only under the name of a period."""
    table = pd.DataFrame({name: np.arange(60), "sales": np.arange(60) % 7})
    with pytest.raises(ValueError, match="No column holds dates"):
        roles.find(table)
    assert roles.find(table.rename(columns={name: "week"})).date == "week"


@pytest.mark.parametrize("kind", ["object", "string"])
def test_equal_texts_are_read_once(kind):
    """The result is the same as if every row was read by itself."""
    text = pd.Series(["1 kg", np.nan, "2 kg", "1 kg", ""], [3, 3, 1, 0, 2])
    text = text.astype(kind).rename("weight")
    seen = []

    def shorter(values):
        seen.extend(values)
        return values.str.replace(" kg", "")

    found = _messy_text.each(text, shorter)
    assert seen == ["1 kg", "2 kg", ""]
    pd.testing.assert_series_equal(
        found, text.str.replace(" kg", ""), check_dtype=False
    )
