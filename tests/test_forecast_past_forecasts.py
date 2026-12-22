# SPDX-License-Identifier: SUL-1.0
"""A file of past forecasts must be read, scored and doubted correctly."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import past_forecasts

check_forecasts = past_forecasts.check_forecasts
HONEST = "Made without knowing the outcome"
LAST = "Beats repeating the last known value"
SEASON = "Beats repeating the last season"
BIAS = "Neither too high nor too low on average"
RANGES = "Ranges hold as often as they claim"
TREND = "Not getting worse over time"


def world(seed: int = 0, items: int = 8, months: int = 48, bias: float = 0.0):
    """Monthly sales and honest forecasts one to three months ahead."""
    random = np.random.default_rng(seed)
    dates, time = pd.date_range("2022-01-01", periods=months, freq="MS"), (
        np.arange(months)
    )
    actuals, forecasts = [], []
    for item in range(items):
        level, phase = np.exp(random.normal(5, 1)), random.uniform(0, 6)
        mean = level * (1 + 0.3 * np.sin(2 * np.pi * time / 12 + phase))
        sold = np.round(mean * np.exp(random.normal(0, 0.12, months)))
        name = f"SKU-{item}"
        actuals.append(
            pd.DataFrame({"Month": dates, "SKU": name, "Sales": sold})
        )
        for lead in (1, 2, 3):
            forecasts.append(
                pd.DataFrame(
                    {
                        "Month": dates,
                        "SKU": name,
                        "Forecast": np.round(mean * (1 + bias), 1),
                        "Forecast date": dates
                        - pd.offsets.MonthBegin(lead)
                        + pd.Timedelta(5, "D"),
                        "Best": mean,
                    }
                )
            )
    forecasts = pd.concat(forecasts, ignore_index=True)
    actuals = pd.concat(actuals, ignore_index=True)
    kept = forecasts[forecasts["Month"] >= "2024-01-01"]
    return kept.reset_index(drop=True), actuals


def lines(result) -> dict[str, tuple[str, str]]:
    """Returns the status and finding of each check of one forecaster."""
    table = result.checks
    assert table["model"].nunique() == 1
    return {row.check: (row.status, row.finding) for row in table.itertuples()}


def with_sales(forecasts, actuals):
    """Puts the outcome next to each forecast."""
    return forecasts.merge(actuals, on=["Month", "SKU"])


def test_honest_forecasts_pass():
    forecasts, actuals = world()
    before = forecasts.copy(deep=True), actuals.copy(deep=True)
    result = check_forecasts(forecasts.drop(columns="Best"), actuals)
    assert result.failures == ()
    found = lines(result)
    assert found[HONEST][0] == found[LAST][0] == found[BIAS][0] == "pass"
    pd.testing.assert_frame_equal(forecasts, before[0])
    pd.testing.assert_frame_equal(actuals, before[1])


def test_numbers_match_a_plain_loop():
    """Recomputes every guess and total from the raw tables row by row."""
    forecasts, actuals = world(seed=3, items=3)
    forecasts = forecasts.sample(frac=1, random_state=0)
    result = check_forecasts(forecasts.drop(columns="Best"), actuals)
    sales = actuals.set_index(["SKU", "Month"])["Sales"]
    rows = result.rows.set_index(["item", "ds", "made"])
    misses, last_misses, dates = [], [], []
    for row in forecasts.to_dict("records"):
        month, made = row["Month"], row["Forecast date"]
        # The month of the forecast date isn't over yet.
        known = made.to_period("M").to_timestamp() - pd.DateOffset(months=1)
        last = sales[row["SKU"], known]
        year = month - pd.DateOffset(years=1)
        found = rows.loc[(row["SKU"], month, made)]
        assert found["last"] == last
        assert found["season"] == sales[row["SKU"], year]
        assert found["ahead"] == len(pd.date_range(known, month, freq="MS")) - 1
        misses.append(abs(row["Forecast"] - sales[row["SKU"], month]))
        last_misses.append(abs(last - sales[row["SKU"], month]))
        dates.append(made)
    table = result.table.iloc[0]
    assert table["mae"] == pytest.approx(np.mean(misses))
    by_date = pd.DataFrame({"own": misses, "last": last_misses})
    by_date = by_date.groupby(dates).mean().mean()
    skill = 1 - by_date["own"] / by_date["last"]
    assert table["better_than_last"] == pytest.approx(skill, abs=1e-6)
    share = result.by_item.set_index("item")["share_of_error"]
    joined = with_sales(forecasts, actuals)
    miss = (joined["Forecast"] - joined["Sales"]).abs()
    expected = miss.groupby(joined["SKU"]).sum() / miss.sum()
    pd.testing.assert_series_equal(
        share.sort_index(), expected, check_names=False
    )
    assert share.is_monotonic_decreasing
    assert result.by_month["error"].sum() == pytest.approx(miss.sum())


def test_one_table_gives_the_same_answer_as_two():
    forecasts, actuals = world()
    forecasts = forecasts.drop(columns="Best")
    joined = with_sales(forecasts, actuals)
    early = actuals[actuals["Month"] < "2024-01-01"]
    one = check_forecasts(pd.concat([early, joined], ignore_index=True))
    two = check_forecasts(forecasts, actuals)
    pd.testing.assert_frame_equal(one.table, two.table)
    pd.testing.assert_frame_equal(one.checks, two.checks)


@pytest.mark.parametrize("bias, side", [(0.1, "high"), (-0.1, "low")])
def test_bias_is_found_in_both_directions(bias, side):
    forecasts, actuals = world(bias=bias)
    result = check_forecasts(forecasts.drop(columns="Best"), actuals)
    status, finding = lines(result)[BIAS]
    assert status == "fail"
    assert f"too {side}" in finding
    joined = with_sales(forecasts, actuals)
    share = (joined["Forecast"] - joined["Sales"]).sum() / joined["Sales"].sum()
    assert f"{abs(share):.1%} of the actual total" in finding


def test_exact_copies_give_a_forecast_away():
    forecasts, actuals = world()
    joined = with_sales(forecasts, actuals)
    copied = np.random.default_rng(0).random(len(joined)) < 0.1
    forecasts["Forecast"] = joined["Sales"].where(copied, joined["Forecast"])
    result = check_forecasts(forecasts.drop(columns="Best"), actuals)
    assert HONEST in result.failures
    assert "equal the actual value exactly" in lines(result)[HONEST][1]


def test_forecasts_much_better_than_any_guess_are_doubted():
    forecasts, actuals = world()
    joined = with_sales(forecasts, actuals)
    noise = np.random.default_rng(0).normal(1, 0.01, len(joined))
    forecasts["Forecast"] = joined["Sales"] * noise
    result = check_forecasts(forecasts.drop(columns="Best"), actuals)
    assert HONEST in result.failures


def test_forecasts_that_react_to_later_months_are_doubted():
    """Forecasts of three months ahead that move with last month's sales."""
    forecasts, actuals = world()
    sales = actuals.set_index(["SKU", "Month"])["Sales"]
    previous = [
        sales[item, month - pd.DateOffset(months=1)]
        for item, month in zip(forecasts["SKU"], forecasts["Month"])
    ]
    usual = forecasts.groupby("SKU")["Best"].transform("mean")
    forecasts["Forecast"] = 0.3 * forecasts["Best"] + 0.7 * np.array(previous)
    far = forecasts["Month"] - forecasts["Forecast date"] > pd.Timedelta(
        70, "D"
    )
    result = check_forecasts(forecasts[far].drop(columns="Best"), actuals)
    assert HONEST in result.failures
    assert usual.gt(0).all()


def test_following_the_last_value_is_honest_when_sales_drift_slowly():
    """The last known value resembles later ones without knowing them."""
    random = np.random.default_rng(4)
    weeks = pd.date_range("2023-01-02", periods=120, freq="W-MON")
    sales = 500 + random.normal(0, 10, (120, 4)).cumsum(axis=0)
    actuals = pd.DataFrame(sales, weeks, list("abcd")).rename_axis("ds")
    actuals = actuals.reset_index().melt("ds", var_name="item", value_name="y")
    # A forecast made in week 7 for week 10 knows the sales of week 6.
    forecasts = actuals.assign(
        made=actuals["ds"] - pd.Timedelta(3, "W"),
        forecast=actuals.groupby("item")["y"].shift(4)
        + random.normal(0, 2, len(actuals)),
    ).drop(columns="y")
    result = check_forecasts(forecasts.dropna(), actuals)
    assert lines(result)[HONEST][0] == "pass"


def test_forecasts_dated_after_the_fact_are_left_out():
    forecasts, actuals = world()
    late = np.arange(len(forecasts)) % 10 == 0
    forecasts.loc[late, "Forecast date"] = forecasts["Month"] + pd.Timedelta(
        40, "D"
    )
    result = check_forecasts(forecasts.drop(columns="Best"), actuals)
    assert HONEST in result.failures
    assert f"{late.sum()} forecasts carry a date after" in str(result)
    assert len(result.rows) == (~late).sum()
    forecasts["Forecast date"] = forecasts["Month"] + pd.Timedelta(40, "D")
    with pytest.raises(ValueError, match="none of them is a forecast"):
        check_forecasts(forecasts.drop(columns="Best"), actuals)


def test_ranges_are_counted_against_their_claim():
    forecasts, actuals = world()
    mean = forecasts["Best"]

    def result(width, **options):
        table = forecasts.drop(columns="Best").assign(
            Low=mean * np.exp(-width), High=mean * np.exp(width)
        )
        return check_forecasts(
            table, actuals, lower="Low", upper="High", **options
        )

    good = result(1.2816 * 0.12, level=0.8)
    assert lines(good)[RANGES][0] == "pass"
    held = good.table["held"].iat[0]
    joined = with_sales(forecasts, actuals)
    inside = (np.log(joined["Sales"] / mean)).abs() <= 1.2816 * 0.12
    assert held == pytest.approx(inside.mean(), abs=0.01)
    narrow = result(0.05, level=0.8)
    assert narrow.failures == (RANGES,)
    assert "too narrow" in lines(narrow)[RANGES][1]
    silent = result(0.05)
    assert lines(silent)[RANGES][0] == "not checked"
    assert result(-0.05, level=0.8).failures == (RANGES,)


def test_the_claimed_share_is_read_from_the_column_names():
    forecasts, actuals = world()
    mean = forecasts["Best"]
    table = forecasts.drop(columns="Best").assign(
        P10=mean * np.exp(-0.154), P90=mean * np.exp(0.154)
    )
    result = check_forecasts(table, actuals)
    assert result.table["claimed"].iat[0] == pytest.approx(0.8)
    # A range that the user names doesn't get the claim of another one.
    own = check_forecasts(
        table.assign(Low=mean * 0.5, High=mean * 2),
        actuals,
        lower="Low",
        upper="High",
    )
    assert own.table["claimed"].isna().all()
    assert own.table["held"].iat[0] > result.table["held"].iat[0]
    assert lines(own)[RANGES][0] == "not checked"


def test_growing_errors_are_found():
    forecasts, actuals = world(items=12)
    late = forecasts["Month"] >= "2025-01-01"
    sign = np.where(np.arange(len(forecasts)) % 2, 1.45, 0.55)
    forecasts["Forecast"] = forecasts["Best"] * np.where(late, sign, 1)
    result = check_forecasts(forecasts.drop(columns="Best"), actuals)
    assert TREND in result.failures
    assert "larger than in the earlier half" in lines(result)[TREND][1]


def test_a_copy_of_the_last_value_is_named_as_such():
    forecasts, actuals = world()
    first = check_forecasts(forecasts.drop(columns="Best"), actuals)
    copied = first.rows[["item", "ds", "made", "last"]]
    result = check_forecasts(
        copied.rename(columns={"last": "forecast"}), actuals
    )
    assert LAST in result.failures
    assert "are that guess" in lines(result)[LAST][1]


def test_several_forecasters_are_ranked_on_shared_targets():
    forecasts, actuals = world()
    noise = np.random.default_rng(1).normal(1, 0.3, len(forecasts))
    table = forecasts.assign(Team=forecasts["Best"] * noise).rename(
        columns={"Best": "System"}
    )
    wide = check_forecasts(
        table.drop(columns="Forecast"), actuals, forecast=["Team", "System"]
    )
    assert wide.table["model"].tolist() == ["System", "Team"]
    assert "1. System: off by" in str(wide)
    assert "System is clearly closer than Team" in str(wide)
    parts = [
        table[["Month", "SKU", "Forecast date"]].assign(
            Model=name, Forecast=table[name]
        )
        for name in ("Team", "System")
    ]
    long = check_forecasts(pd.concat([parts[0][5:], parts[1]]), actuals)
    assert long.table["model"].tolist() == ["System", "Team"]
    assert long.table["forecasts"].tolist() == [len(table) - 5] * 2
    assert any("not every forecaster has" in note for note in long.notes)
    assert any(name.startswith("Team: ") for name in wide.failures)


def test_prices_turn_errors_into_money():
    forecasts, actuals = world()
    prices = {f"SKU-{item}": 1.0 for item in range(8)} | {"SKU-3": 1000.0}
    table = forecasts.drop(columns="Best").assign(
        Price=forecasts["SKU"].map(prices)
    )
    result = check_forecasts(table, actuals, price="Price")
    assert result.by_item["item"].iat[0] == "SKU-3"
    assert "in money" in str(result)
    joined = with_sales(forecasts, actuals)
    miss = (joined["Forecast"] - joined["Sales"]).abs()
    money = (miss * joined["SKU"].map(prices)).sum()
    assert result.table["error"].iat[0] == pytest.approx(money)


def test_messy_files_are_read(tmp_path):
    """Text ids, thousands separators, gaps and unsorted rows."""
    forecasts, actuals = world(items=4)
    table = forecasts.drop(columns="Best").sample(frac=1, random_state=1)
    codes = {f"SKU-{item}": f"00{item}" for item in range(4)}
    table["SKU"] = table["SKU"].map(codes)
    actuals["SKU"] = actuals["SKU"].map(codes)
    clean = check_forecasts(table, actuals)
    table["Month"] = table["Month"].dt.strftime("%b %Y")
    table["Forecast"] = [f"{value:,.1f}" for value in table["Forecast"]]
    table["Forecast date"] = table["Forecast date"].dt.strftime("%Y-%m-%d")
    table.loc[len(table)] = ["Jan 2024", "000", "n/a", ""]
    table.to_csv(tmp_path / "forecasts.csv", index=False)
    actuals.to_csv(tmp_path / "actuals.csv", index=False)
    found = check_forecasts(
        tmp_path / "forecasts.csv", tmp_path / "actuals.csv"
    )
    pd.testing.assert_frame_equal(found.table, clean.table)
    assert sorted(found.by_item["item"]) == ["000", "001", "002", "003"]
    assert any("without a date or a forecast" in note for note in found.notes)


def test_forecasts_without_an_issue_date_assume_one_period():
    forecasts, actuals = world()
    first = forecasts.drop_duplicates(["Month", "SKU"])[
        ["Month", "SKU", "Forecast"]
    ]
    result = check_forecasts(first, actuals)
    assert result.rows["ahead"].eq(1).all()
    assert any("doesn't say when" in note for note in result.notes)
    further = check_forecasts(first, actuals, ahead=3)
    assert further.rows["ahead"].eq(3).all()
    better = further.table["better_than_last"].iat[0]
    assert better > result.table["better_than_last"].iat[0]


def test_published_dates_move_what_was_known():
    """An outcome that was published late can't serve as the last value."""
    forecasts, actuals = world(items=2)
    slow = actuals.assign(available_at=actuals["Month"] + pd.Timedelta(75, "D"))
    usual = check_forecasts(forecasts.drop(columns="Best"), actuals)
    result = check_forecasts(forecasts.drop(columns="Best"), slow)
    joined = usual.rows.merge(
        result.rows, on=["item", "ds", "made"], suffixes=("", "_slow")
    )
    sales = actuals.set_index(["SKU", "Month"])["Sales"]
    for row in joined.itertuples():
        # Published on day 75, so two months are missing on the sixth.
        month = row.made.to_period("M").to_timestamp()
        known = month - pd.DateOffset(months=3)
        assert row.last_slow == sales[row.item, known]


def test_dates_on_no_calendar_are_counted_in_order():
    random = np.random.default_rng(0)
    days = np.sort(random.choice(900, 60, replace=False))
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(days, unit="D")
    data = pd.DataFrame({"date": dates, "forecast": 100.0})
    data["actual"] = 100 + random.normal(0, 5, 60)
    result = check_forecasts(data)
    assert result.rows["last"].iloc[1:].tolist() == data["actual"][:-1].tolist()


def test_one_row_and_constant_values_do_not_break_it():
    data = pd.DataFrame(
        {"date": ["2024-01-01"], "forecast": [5.0], "actual": [7.0]}
    )
    one = check_forecasts(data)
    assert one.table["mae"].iat[0] == 2
    assert one.failures == ()
    dates = pd.date_range("2024-01-01", periods=30)
    flat = pd.DataFrame({"date": dates, "forecast": 3.0, "actual": 3.0})
    result = check_forecasts(flat)
    assert result.table["mae"].iat[0] == 0
    assert HONEST not in result.failures


def test_save_writes_every_table(tmp_path):
    forecasts, actuals = world(items=3)
    result = check_forecasts(forecasts.drop(columns="Best"), actuals)
    result.save(tmp_path / "out")
    names = {path.name for path in (tmp_path / "out").iterdir()}
    assert names == {
        "report.txt",
        "forecasters.csv",
        "checks.csv",
        "by_item.csv",
        "by_month.csv",
        "by_ahead.csv",
        "rows.csv",
    }
    assert (tmp_path / "out" / "report.txt").read_text() == f"{result}\n"
    stored = pd.read_csv(tmp_path / "out" / "by_item.csv")
    pd.testing.assert_frame_equal(stored, result.by_item, check_exact=False)
    with pytest.raises(FileExistsError):
        result.save(tmp_path / "out")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"Forecast": "Notes"}, "forecast"),
        ({"Month": "Text"}, "date"),
    ],
)
def test_columns_that_cannot_be_found_are_named(change, message):
    forecasts, actuals = world(items=2)
    table = forecasts.drop(columns=["Best", "Forecast date"]).astype(str)
    table = table.rename(columns=change)
    table[list(change.values())[0]] = "words"
    with pytest.raises(ValueError, match=message):
        check_forecasts(table, actuals)


def test_clashes_and_mismatches_say_what_to_do():
    forecasts, actuals = world(items=2)
    table = forecasts.drop(columns="Best")
    with pytest.raises(ValueError, match="Items and dates must be written"):
        check_forecasts(table.assign(SKU=table["SKU"] + "x"), actuals)
    with pytest.raises(ValueError, match="several forecasts for 2024-01-01"):
        changing = table.assign(Forecast=range(len(table)))
        check_forecasts(changing.drop(columns="Forecast date"), actuals)
    twice = pd.concat([actuals, actuals.assign(Sales=1.0)])
    with pytest.raises(ValueError, match="several actual values"):
        check_forecasts(table, twice)
    with pytest.raises(ValueError, match="between zero and one"):
        check_forecasts(table, actuals, level=80)
    with pytest.raises(ValueError, match="no rows"):
        check_forecasts(table[:0], actuals)


def test_backtests_of_the_library_can_be_checked():
    """The same errors come out as from the library's own score table."""
    random = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=120)
    data = pd.DataFrame({"unique_id": "a", "ds": dates})
    data["y"] = 10 + np.sin(np.arange(120)) + random.normal(0, 0.2, 120)
    rows = forecast.backtest(
        data, {"naive": forecast.seasonal(1)}, horizon=3, windows=12
    )
    result = check_forecasts(
        rows[["unique_id", "ds", "origin", "prediction", "actual"]],
        date="ds",
        item="unique_id",
        forecast="prediction",
        actual="actual",
        made="origin",
    )
    miss = (rows["prediction"] - rows["actual"]).abs().mean()
    assert result.table["mae"].iat[0] == pytest.approx(miss)


def test_a_few_dates_are_read_like_all_the_others():
    """Alone, 01/07 to 07/07 could also be the seventh of seven months."""
    days = pd.date_range("2025-05-01", "2025-08-31")
    sales = pd.DataFrame({"Date": days, "Actual": np.arange(len(days)) * 3.0})
    week = pd.date_range("2025-07-01", "2025-07-07")
    plan = sales[sales["Date"].isin(week)].assign(Made=days[60])
    plan["Forecast"] = plan["Actual"] + 4
    for table in (plan, sales):
        table["Date"] = table["Date"].dt.strftime("%d/%m/%Y")
    plan["Made"] = plan["Made"].dt.strftime("%d/%m/%Y")
    for tables in ((plan,), (plan.drop(columns=["Actual", "Made"]), sales)):
        result = check_forecasts(*tables)
        assert result.rows["ds"].tolist() == list(week)
        assert result.rows["error"].eq(4).all()
        assert "Read 07/07/2025 in Date as 2025-07-07" in result.report()
