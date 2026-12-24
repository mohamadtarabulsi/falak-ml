# SPDX-License-Identifier: SUL-1.0
"""Tests that cleaning repairs planted faults and leaves good data alone."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_plan

_START = "2025-01-01"


def _sales(count=6, days=200, seed=0):
    """Returns daily series with a weekly pattern, a trend and noise."""
    rng = np.random.default_rng(seed)
    day = np.arange(days)
    frames = []
    for index in range(count):
        level = 10 ** rng.uniform(1, 4)
        shape = 1 + 0.3 * np.sin(2 * np.pi * day / 7) + 0.002 * day
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"s{index:02}",
                    "ds": pd.date_range(_START, periods=days, unit="ns"),
                    "y": level * shape * rng.lognormal(0, 0.1, days),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _plant(frame, rows, change):
    """Changes the targets of some rows."""
    result = frame.copy()
    result.loc[rows, "y"] = change(result.loc[rows, "y"])
    return result


def test_spreadsheet():
    """Reads formatted text, removes copies and blanks what is wrong."""
    source = _sales(1, 90)
    source["ds"] = source["ds"].dt.strftime("%d/%m/%Y")
    source["y"] = [f"€ {value:,.2f}" for value in source["y"]]
    source.loc[20, "y"] = "€ 9,999,999.00"
    source.loc[30, "y"] = "-999"
    source.loc[40, "y"] = "closed"
    source = pd.concat([source, source.iloc[[5]]]).drop(index=60)
    source = source.sample(frac=1, random_state=0)
    names = {"unique_id": "Shop", "ds": "Date", "y": "Sales"}
    source = source.rename(columns=names)
    before = source.copy()
    clean = forecast.clean_data(
        source, columns={v: k for k, v in names.items()}
    )
    pd.testing.assert_frame_equal(source, before)
    assert clean.freq == "D" and clean.longest_gap == 1
    assert len(clean.data) == 89 and clean.data["ds"].is_monotonic_increasing
    blank = clean.data.loc[clean.data["y"].isna(), "ds"].dt.day_of_year
    assert blank.tolist() == [21, 31, 41]
    changes = clean.changes.set_index("ds")
    assert changes.loc["2025-01-06", "action"] == "removed"
    assert changes.loc["2025-01-21", "old"] == 9_999_999
    row = changes.loc["2025-02-10", "row"]
    assert before["Sales"].iloc[row - 1] == "closed"
    text = str(clean)
    assert "Date" not in text and "closed blank" in text
    assert "Pass max_gap=1 to Predictor" in text


def test_good_data_stays():
    """Leaves ordinary and jumpy series as they are."""
    data = _sales(30)
    clean = forecast.clean_data(data)
    pd.testing.assert_frame_equal(clean.data, data)
    assert clean.changes.empty and clean.findings.empty
    # Sales that swing by a factor of 100 look normal in such a series.
    rng = np.random.default_rng(1)
    wild = data.assign(y=10 ** rng.uniform(0, 3, len(data)))
    assert forecast.clean_data(wild).changes.empty


@pytest.mark.parametrize("factor", [100, 1000, 1e6, 0.01])
def test_typos(factor):
    """Finds single values with misplaced digits."""
    data = _sales(20)
    rng = np.random.default_rng(2)
    rows = np.arange(20) * 200 + rng.integers(0, 200, 20)
    clean = forecast.clean_data(_plant(data, rows, lambda y: y * factor))
    assert set(clean.changes["row"] - 1) == set(rows)
    good = clean.data["y"].notna()
    assert good.sum() == len(data) - 20
    pd.testing.assert_frame_equal(clean.data[good], data[good])


def test_later_rows_do_not_change_older_verdicts():
    """Judges each value like someone who sees at most three later rows."""
    data = _sales(40)
    rng = np.random.default_rng(3)
    rows = np.arange(80) * 100 + rng.integers(0, 100, 80)
    data = _plant(data, rows, lambda y: y * rng.choice([100, 0.001], len(y)))
    data.loc[rng.choice(len(data), 10), "y"] = -999
    full = forecast.clean_data(data, freq="D").data
    assert full["y"].isna().sum() == 90
    for end in pd.to_datetime(["2025-02-10", "2025-04-01", "2025-06-01"]):
        part = forecast.clean_data(data[data["ds"] <= end], freq="D").data
        settled = end - pd.Timedelta(3, "D")
        old = part[part["ds"] < settled].reset_index(drop=True)
        new = full[full["ds"] < settled].reset_index(drop=True)
        pd.testing.assert_frame_equal(old, new)


def test_units():
    """Moves older rows, or a stretch in the middle, to the latest unit."""
    data = _sales(2)
    grams = _plant(data, slice(0, 119), lambda y: y * 1000)
    grams = _plant(grams, slice(250, 269), lambda y: y / 100)
    clean = forecast.clean_data(grams)
    np.testing.assert_allclose(clean.data["y"], data["y"])
    assert (clean.changes["action"] == "rescaled").all()
    assert len(clean.changes) == 140
    report = forecast.clean_data(grams, fix="none")
    pd.testing.assert_frame_equal(report.data, grams)
    assert set(report.findings["fix"]) == {"units"}
    # 300 times is no unit, so only the reader can say what happened.
    odd = forecast.clean_data(_plant(data, slice(100, 199), lambda y: y * 300))
    assert odd.changes.empty
    assert "30 times larger" in odd.findings["finding"].iat[0]


def test_doubtful_values_are_only_reported():
    """Leaves zeros, repeats and copies for the reader to decide."""
    data = _sales(3, 200)
    data["y"] += 50
    data = _plant(data, slice(100, 103), lambda y: y * 0)
    data.loc[350:365, "y"] = data.loc[340, "y"]
    data.loc[400:, "y"] = data.loc[200:399, "y"].to_numpy()
    clean = forecast.clean_data(data)
    assert clean.changes.empty
    findings = clean.findings.set_index("fix")
    assert findings.loc["zeros", "rows"] == 4
    assert findings.loc["zeros", "start"] == data["ds"].iat[100]
    assert set(findings.loc["stuck", "unique_id"]) == {"s01", "s02"}
    assert findings.loc["", "finding"] == "its latest 50 values equal s01"
    fixed = forecast.clean_data(data, fix="all")
    assert fixed.data["y"].isna().sum() == 4 + 2 * 15
    only = forecast.clean_data(data, fix=("auto", "zeros"))
    assert only.data["y"].isna().sum() == 4
    assert 'Add "zeros" to fix' in str(clean)


def _ends(data, change):
    """Returns the findings about the last value of the first series."""
    rows = data.index[data["unique_id"] == "s00"][-1:]
    findings = forecast.clean_data(_plant(data, rows, change)).findings
    return findings[findings["finding"].str.contains("far below all earlier")]


@pytest.mark.parametrize("days", [200, 14])
def test_a_last_value_far_below_the_others_is_questioned(days):
    """A week with two days of sales looks like that."""
    found = _ends(_sales(2, days), lambda y: y * 0.2)
    assert found["unique_id"].tolist() == ["s00"]
    assert "Leave it out if" in found["finding"].iat[0]


@pytest.mark.parametrize(
    "days,part,quiet",
    [
        # An ordinary end.
        (200, 1.0, False),
        # Sales as low as on other days.
        (200, 0.2, True),
        # Too few values to know what is usual.
        (12, 0.2, False),
    ],
)
def test_usual_last_values_are_no_question(days, part, quiet):
    data = _sales(2, days)
    if quiet:
        data = _plant(data, [50, 90], lambda y: y * 0.1)
    assert _ends(data, lambda y: y * part).empty


def test_codes_in_inputs():
    """Points to -999 in a column that a model would learn from."""
    data = _sales(2, 60).assign(heat=20.0, y=1.0)
    data.loc[70, "heat"] = -999
    clean = forecast.clean_data(data)
    assert clean.findings["finding"].tolist() == [
        "heat is -999 on 2025-01-11, which looks like a code for a missing "
        "value"
    ]


def test_many_typos_are_not_blanked():
    """Asks instead when a rule would change much of a series."""
    data = _sales(1)
    rows = np.arange(20, 200, 10)
    clean = forecast.clean_data(_plant(data, rows, lambda y: y * 100))
    assert clean.changes.empty
    assert "too many to blank" in clean.findings["finding"].iat[0]


def test_orders_become_periods():
    """Adds up order lines and leaves out a period that is cut off."""
    rng = np.random.default_rng(4)
    stamps = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        np.sort(rng.uniform(0, 365 - 12, 4000)), unit="D"
    )
    orders = pd.DataFrame({"ds": stamps, "y": 1.0, "price": "2.50"})
    daily = forecast.clean_data(orders, combine="sum")
    assert daily.freq == "D" and daily.data["y"].sum() == 4000
    assert daily.data["price"].eq(2.5).all()
    months = forecast.clean_data(orders, combine="sum", freq="MS")
    assert len(months.data) == 11
    assert months.changes["reason"].iat[0].startswith("last period")
    mean = forecast.clean_data(orders, combine="mean", freq="ME")
    assert len(mean.data) == 12 and mean.data["ds"].dt.is_month_end.all()
    sparse = orders[orders["ds"].dt.day != 9]
    missing = forecast.clean_data(sparse, combine="sum")
    assert missing.longest_gap == 1
    filled = forecast.clean_data(sparse, combine="sum", empty=0)
    assert filled.longest_gap == 0 and filled.data["y"].eq(0).sum() == 12


def test_running_period():
    """Leaves out a month that has not ended when the data was taken."""
    for freq in ("MS", "ME"):
        dates = pd.date_range("2023-01-01", periods=24, freq=freq)
        data = pd.DataFrame({"ds": dates, "y": np.arange(24.0) + 50})
        clean = forecast.clean_data(data, as_of="2024-12-20T09:00Z")
        assert len(clean.data) == 23 and "unique_id" not in clean.data
        assert clean.changes["old"].tolist() == [73]
        kept = forecast.clean_data(data, as_of="2025-01-01")
        assert len(kept.data) == 24
        early = forecast.clean_data(data, as_of="2024-10-20", fix="none")
        assert early.findings["fix"].tolist() == ["unfinished", ""]


@pytest.mark.parametrize(
    "freq",
    ["15min", "h", "D", "B", "W-WED", "MS", "ME", "QS-FEB", "QE-DEC", "YS-APR"],
)
def test_calendar_with_missing_rows(freq):
    """Names the calendar although one row in ten is missing."""
    dates = pd.date_range("2001-01-01", periods=60, freq=freq)
    kept = np.random.default_rng(5).random(60) > 0.1
    kept[[0, -1]] = True
    data = pd.DataFrame({"ds": dates, "y": np.arange(60) + 100})[kept]
    clean = forecast.clean_data(data, as_of="2100-01-01")
    found = pd.date_range("2001-01-01", periods=60, freq=clean.freq)
    assert found.equals(dates)
    assert clean.longest_gap == np.diff(np.flatnonzero(kept)).max() - 1


@pytest.mark.parametrize(
    "form", ["%m/%d/%Y", "%d/%m/%Y", "%Y%m%d", "%d-%b-%y", "%B %d, %Y"]
)
def test_date_formats(form):
    """Picks the order of day and month that gives a regular calendar."""
    for freq in ("D", "MS", "W-MON"):
        dates = pd.date_range("2023-10-01", periods=14, freq=freq)
        data = pd.DataFrame({"ds": dates.strftime(form), "y": 5.0})
        clean = forecast.clean_data(data)
        assert clean.data["ds"].tolist() == dates.tolist()
    # Twelve first days of a month could also be twelve days in January.
    dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    data = pd.DataFrame({"ds": dates.strftime("%m/%d/%Y"), "y": 5.0})
    clean = forecast.clean_data(data)
    assert clean.freq == "MS" and "could be swapped" in clean.notes[0]


@pytest.mark.parametrize("zone", ["America/New_York", "Asia/Tokyo"])
@pytest.mark.parametrize("freq", ["D", "B", "MS"])
def test_local_midnights(zone, freq):
    """Clock changes and offsets to UTC leave daily rows on their own day."""
    dates = pd.date_range("2019-02-04", periods=60, freq=freq)
    local = pd.Series(dates.tz_localize(zone))
    for column in (local, local.map(pd.Timestamp.isoformat), local.map(str)):
        clean = forecast.clean_data(pd.DataFrame({"ds": column, "y": 5.0}))
        assert clean.data["ds"].tolist() == dates.tolist()
        assert (clean.freq, clean.longest_gap) == (freq, 0)
        assert "local days" in clean.notes[0]


def test_other_moments_stay_in_utc():
    """Hours, UTC days and days with release times keep their moment."""
    zone = "America/New_York"
    hours = pd.date_range("2025-03-08", periods=60, freq="h", tz=zone)
    days = pd.date_range("2025-01-01", periods=60, tz=zone)
    utc = pd.date_range("2025-01-01", periods=60, tz="UTC")
    released = {"available_at": days + pd.Timedelta(30, "h")}
    for dates, extra in ((hours, {}), (utc, {}), (days, released)):
        table = pd.DataFrame({"ds": dates, "y": 5.0, **extra})
        clean = forecast.clean_data(table)
        moments = dates.tz_convert("UTC").tz_localize(None)
        assert clean.data["ds"].tolist() == moments.tolist()
        assert not clean.notes


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
def test_time_zones_in_coarser_units(unit):
    """Parquet files store microseconds, which must not look like a change."""
    utc = pd.date_range("2025-01-01", periods=90, tz="UTC").as_unit(unit)
    local = utc.tz_localize(None).tz_localize("America/New_York")
    for dates, notes in ((utc, 0), (local, 1)):
        clean = forecast.clean_data(pd.DataFrame({"ds": dates, "y": 5.0}))
        assert clean.data["ds"].dtype == np.dtype("datetime64[ns]")
        assert len(clean.notes) == notes


def test_decimal_commas():
    """Reads European numbers and says so."""
    dates = pd.date_range("2024-01-01", periods=4)
    data = pd.DataFrame({"ds": dates, "y": ["1.234,5", "(7)", "", "12,25"]})
    clean = forecast.clean_data(data)
    assert clean.data["y"].tolist()[:2] == [1234.5, -7]
    assert np.isnan(clean.data["y"].iat[2])
    assert "decimal comma" in clean.notes[0]


def test_labels_and_steps():
    """Accepts whole-number steps and IDs that Excel turned into floats."""
    data = pd.DataFrame(
        {"unique_id": [1.0, 1.0, 1.0], "ds": [3, 1, 2], "y": [3, 1, 2]}
    )
    data["code"] = ["007", "007", "007"]
    clean = forecast.clean_data(data)
    assert clean.freq == 1 and clean.data["y"].tolist() == [1, 2, 3]
    assert clean.data["unique_id"].tolist() == ["1", "1", "1"]
    assert clean.data["code"].tolist() == ["007", "007", "007"]


def test_trains_like_the_original():
    """Restores the accuracy that a few typos destroy."""
    data = _sales(6, 214, seed=7)
    end = data["ds"].max() - pd.Timedelta(14, "D")
    train, test = data[data["ds"] <= end], data[data["ds"] > end]
    rng = np.random.default_rng(8)
    rows = rng.choice(train.index, 6, replace=False)
    broken = _plant(train, rows, lambda y: y * 1000)

    def loss(history, gap=0):
        model = forecast.Predictor(14, max_gap=gap)
        model.fit_single(history, forecast.regression())
        error = model.predict()["prediction"].to_numpy() - test["y"].to_numpy()
        return np.abs(error / test["y"]).mean()

    clean = forecast.clean_data(broken)
    assert loss(clean.data, clean.longest_gap) < 1.2 * loss(train)
    assert loss(broken) > 3 * loss(train)


@pytest.mark.parametrize(
    "data, options, message",
    [
        ({"when": ["2025-01-01"], "y": [1]}, {}, "Missing columns"),
        ({"ds": ["soon", "later"], "y": [1, 2]}, {}, "Cannot read dates"),
        ({"ds": ["2025-01-01"] * 2, "y": [1, 2]}, {}, "2 rows for"),
        ({"ds": ["2025-01-01"], "y": [1]}, {}, "no series has two"),
        ({"ds": ["2025-01-01"], "y": ["a lot"]}, {}, "holds text"),
        ({"ds": ["2025-01-01"], "y": [1]}, {"fix": "magic"}, "fix accepts"),
        (
            {"ds": ["2025-01-01"], "y": [1]},
            {"combine": "add"},
            "combine accepts",
        ),
        (
            {"ds": ["2025-01-01", "2025-02-12", "2025-03-26"], "y": [1, 2, 3]},
            {},
            "matches no calendar",
        ),
        ({"ds": [], "y": []}, {}, "no rows"),
        ({"ds": ["2025-01-01"], "y": [None]}, {"freq": "D"}, "No usable"),
    ],
)
def test_clear_errors(data, options, message):
    """Says what is wrong and what to pass."""
    with pytest.raises(ValueError, match=message):
        forecast.clean_data(pd.DataFrame(data), **options)


def _receipts():
    """Single sales of one shop, where most lines look alike."""
    rng = np.random.default_rng(5)
    days = np.repeat(pd.date_range("2025-01-01", periods=60), 20)
    units = rng.integers(1, 4, len(days))
    return pd.DataFrame({"unique_id": "tea", "ds": days, "y": units})


def test_equal_sales_all_count_when_they_are_added_up():
    sales = _receipts()
    clean = forecast.clean_data(sales, combine="sum")
    assert clean.data["y"].sum() == sales["y"].sum()
    assert "the same as an earlier one" in str(clean)
    # Your own list of repairs is followed to the letter.
    strict = forecast.clean_data(sales, combine="sum", fix=["duplicates"])
    assert strict.data["y"].sum() == sales.drop_duplicates()["y"].sum()


def test_copies_are_found_by_order_number_or_date():
    sales = _receipts().assign(order=range(1200))
    twice = pd.concat([sales, sales[:90]])
    clean = forecast.clean_data(twice, combine="sum")
    assert clean.data["y"].sum() == sales["y"].sum()
    assert len(clean.changes) == 90

    daily = _receipts().groupby(["unique_id", "ds"], as_index=False).sum()
    twice = pd.concat([daily, daily[:9]])
    clean = forecast.clean_data(twice, combine="sum", freq="W")
    once = forecast.clean_data(daily, combine="sum", freq="W")
    pd.testing.assert_frame_equal(clean.data, once.data)


def test_a_list_that_only_says_one_needs_a_way_to_add_up():
    sales = _receipts().assign(y=1)
    with pytest.raises(ValueError, match="combine"):
        forecast.clean_data(sales)
    clean = forecast.clean_data(sales, combine="sum")
    assert clean.data["y"].eq(20).all()


def test_copies_of_quiet_days_are_no_sales():
    quiet = pd.DataFrame(
        {
            "unique_id": "tea",
            "ds": pd.date_range("2025-01-01", periods=300),
            "y": [0] * 290 + [3] * 10,
        }
    )
    clean = forecast.clean_data(pd.concat([quiet, quiet]))
    assert clean.data["y"].sum() == 30


@pytest.mark.parametrize("units", [None, 1])
def test_automatic_mode_keeps_equal_sales(units):
    sales = _receipts().rename(columns={"ds": "Day", "y": "Units"})
    sales["Units"] = units or sales["Units"]
    plan = _auto_plan.Plan()
    clean, _ = _auto_plan.rows(plan, sales)
    assert clean.data["y"].sum() == sales["Units"].sum()
    assert "duplicates" not in plan.values["fix"]
    assert "separate sales" in plan.reasons["fix"]


def test_a_value_for_empty_periods_works_without_combine():
    dates = pd.date_range("2025-01-06", periods=60)
    sold = np.random.default_rng(0).random(60) < 0.6
    sold[[0, -1]] = True
    rows = pd.DataFrame({"ds": dates[sold], "y": 4.0})
    clean = forecast.clean_data(rows, empty=0)
    assert clean.freq == "D" and clean.longest_gap == 0
    np.testing.assert_array_equal(clean.data["y"], 4.0 * sold)
    assert clean.notes == (
        f"Added {60 - sold.sum()} periods without a row as 0",
    )
    # Rows of one day add up, as with combine="sum".
    twice = forecast.clean_data(pd.concat([rows, rows]), empty=0, fix=())
    np.testing.assert_array_equal(twice.data["y"], 8.0 * sold)
    average = forecast.clean_data(rows, empty=0, combine="mean")
    pd.testing.assert_frame_equal(average.data, clean.data)
