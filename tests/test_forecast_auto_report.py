# SPDX-License-Identifier: SUL-1.0
"""What the report of an automatic forecast says about its numbers."""

import dataclasses
import re

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _look
from falak_ml.forecast import _auto_report
from falak_ml.forecast import advanced
from falak_ml.forecast import auto
from falak_ml.forecast import write_excel


def _run(data, horizon, target=None, **change):
    quick = {"preset": None, "models": ["seasonal"], "trust": "none"}
    return auto(
        data,
        horizon,
        target=target,
        quality="fast",
        pretrained=False,
        change={**quick, **change},
    )


def _words(result):
    """Joins the wrapped lines of the report."""
    return " ".join(str(result).split())


def _monthly(step):
    """A yearly pattern on a straight line, 60 months long."""
    dates = pd.date_range("2021-01-01", periods=60, freq="MS")
    noise = np.random.default_rng(0).normal(size=60)
    wave = 100 * np.sin(np.arange(60) * 2 * np.pi / 12)
    sales = 2000 + step * np.arange(60) + wave + noise
    return pd.DataFrame({"Month": dates, "Sales": sales})


@pytest.mark.parametrize(
    ("step", "side", "where"), [(10, "low", "above"), (-10, "high", "below")]
)
def test_a_forecast_that_leans_stays_in_its_range_and_says_so(
    step, side, where
):
    # Last year again misses the growth of twelve months every time.
    result = _run(_monthly(step), 3)
    table = result.forecast
    inside = table["forecast"].between(table["low"], table["high"])
    assert inside.all()
    truth = 2000 + step * np.arange(60, 63)
    truth = truth + 100 * np.sin(np.arange(60, 63) * 2 * np.pi / 12)
    assert np.logical_and(table["low"] < truth, truth < table["high"]).all()
    count = 3 * result.settings.calibration_windows
    text = _words(result)
    assert f"{count} of {count} past forecasts were too {side}, by 1" in text
    assert f"real values are more likely {where} the forecast" in text
    # Many doubtful values do not push this line out of the report.
    rows = [("a", None, None, 1, f"value {n} is odd", "") for n in range(9)]
    findings = pd.DataFrame(rows, columns=result.clean.findings.columns)
    clean = dataclasses.replace(result.clean, findings=findings)
    text = _words(dataclasses.replace(result, clean=clean))
    assert f"more likely {where} the forecast - a: value 0 is odd" in text
    assert "a: value 4 is odd - 4 more" in text


def test_a_forecast_without_a_lean_has_no_such_line():
    result = _run(_monthly(0), 3)
    table = result.forecast
    assert (table["low"] < table["forecast"]).all()
    assert (table["forecast"] < table["high"]).all()
    assert "past forecasts were too" not in _words(result)


def _rare(days=140):
    """Goods that sell on one day in five, in amounts from 1 to 9."""
    rng = np.random.default_rng(4)
    sold = np.where(rng.random(days) < 0.2, rng.integers(1, 10, days), 0)
    dates = pd.date_range("2026-01-01", periods=days)
    return pd.DataFrame({"Date": dates, "Units": sold})


def _miss(errors):
    """Returns the plain average and the one that squares give."""
    return errors.abs().mean(), (errors**2).mean() ** 0.5


def test_the_average_miss_is_an_average_for_rare_sales():
    data = _rare()
    result = _run(data, 7, models=["tsb"], metric="rmsse")
    fitted = result.predictor
    rows = pd.concat(
        [fitted.validation_predictions(), fitted.calibration_predictions()]
    )
    rows = rows[rows["model"] == "ensemble"]
    tested = data.iloc[-len(rows) :]
    assert rows["actual"].sum() == tested["Units"].sum()
    average, root = _miss(rows["actual"] - rows["prediction"])
    # The simple guess is the value of the same day a week earlier.
    week, week_root = _miss(data["Units"].diff(7).iloc[-len(rows) :])
    less = 1 - average / week, 1 - root / week_root
    # Squares alone would hide that last week's value is closer on average.
    assert less[0] < -0.05 and less[1] > 0.05
    text = _words(result)
    share = average / tested["Units"].mean()
    assert f"missed by {average:,.4g} on average, or {share:.0%} of" in text
    assert (
        f"That is {-less[0]:.0%} more than repeating last week. "
        f"Counting large misses more, that is {less[1]:.0%} less than "
        "repeating last week." in text
    )


def test_other_goods_get_one_comparison():
    text = _words(_run(_monthly(10), 3))
    assert "That is the same as repeating last year." in text
    assert "Counting large misses" not in text


def _german():
    """Sales with German dates and decimal commas."""
    dates = pd.date_range("2026-01-01", periods=60)
    sales = [f"{value:.2f}".replace(".", ",") for value in np.arange(60) + 0.5]
    return pd.DataFrame({"Tag": dates.strftime("%d.%m.%Y"), "Umsatz": sales})


def test_notes_name_the_columns_of_the_table(tmp_path):
    path = tmp_path / "umsatz.csv"
    _german().to_csv(path, index=False)
    look = _look.look(str(path), None, None)["from_file"]["report"]
    several = _german().assign(Kosten="1,5")
    both = _words(_run(several, 7, target=["Umsatz", "Kosten"]))
    for text, target in ((look, "Umsatz"), (both, "Umsatz, Kosten")):
        assert "Read 01.03.2026 in Tag as 2026-03-01" in text
        assert f"Read {target} with a decimal comma" in text


def _around(level, season=0, noise=10, seed=0, days=300, stores=2):
    """Noise around a level, with a weekly pattern of the given size."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=days)
    week = season * np.sin(dates.day_of_week * 2 * np.pi / 7)
    parts = [
        pd.DataFrame(
            {
                "Date": dates,
                "Store": f"s{size}",
                "Sales": size * (level + week + rng.normal(0, noise, days)),
            }
        )
        for size in range(1, stores + 1)
    ]
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("seed", [0, 1])
def test_noise_does_not_read_like_a_success(seed):
    text = _words(_run(_around(100, seed=seed), 7, models=["seasonal", "ets"]))
    # Any average misses less than last week does, which is no skill.
    assert "% less than repeating last week. The average of the past" in text
    assert "a pattern to learn" in text or "so use that instead" in text


def test_a_pattern_needs_no_word_on_the_average():
    for season in (15, 60):
        data = _around(100, season=season)
        text = _words(_run(data, 7, models=["seasonal", "ridge"]))
        assert "less than repeating last week. What was done" in text


def test_the_average_of_the_past_knows_no_later_value():
    dates = pd.date_range("2026-01-01", periods=9)
    parts = [
        pd.DataFrame({"unique_id": name, "ds": dates, "y": values})
        for name, values in {"a": np.arange(9.0), "b": np.full(9, 4.0)}.items()
    ]
    rows = pd.DataFrame(
        {
            "unique_id": ["a", "a", "b"],
            "train_end": dates[[2, 6, 6]],
            "reference": 0.0,
        }
    )
    # pylint: disable-next=protected-access
    found = _auto_report._averaged(rows, pd.concat(parts, ignore_index=True))
    assert found["reference"].tolist() == [1.0, 3.0, 4.0]


def test_a_forecast_worse_than_the_average_says_so():
    data = _around(100)
    result = _run(data, 7)
    rows = result.predictor.validation_predictions()
    rows = pd.concat([rows, result.predictor.calibration_predictions()])
    rows = rows[rows["model"] == "ensemble"]
    sales = data.set_index(["Store", "Date"])["Sales"]
    # The average of everything that was known on each past date.
    usual = [
        sales[row.unique_id][: row.origin - pd.Timedelta(1, "D")].mean()
        for row in rows.itertuples()
    ]
    miss = (rows["actual"] - rows["prediction"]).abs().mean()
    less = 1 - (rows["actual"] - usual).abs().mean() / miss
    assert less > 0.2
    assert (
        "That is the same as repeating last week. The average of the past "
        f"misses by {less:.0%} less, so use that instead." in _words(result)
    )


def test_a_lone_value_is_listed():
    data = _around(100, season=30)
    mistake = data["Store"].eq("s1") & data["Date"].eq("2026-03-10")
    data.loc[mistake, "Sales"] = 1204
    assert (
        "s1: 1,204 on 2026-03-10 is more than 4 times any other value. "
        "Blank it if it is a mistake" in _words(_run(data, 7))
    )


def _section(text, heading):
    """Returns the bullets below a heading, each on one line."""
    block = text.partition(f"\n{heading}\n")[2].partition("\n\n")[0]
    lines = re.sub(r"\n  +", " ", block).splitlines()
    return [line.removeprefix("- ") for line in lines]


def _short(count):
    """Nine weeks of several stores, and the four weeks after them."""
    rng = np.random.default_rng(5)
    dates = pd.date_range("2026-01-05", periods=13, freq="7D")
    data = pd.DataFrame(
        {
            "Week": np.tile(dates, count),
            "Store": np.repeat([f"s{place:03}" for place in range(count)], 13),
            "Sales": rng.normal(100, 10, 13 * count),
        }
    )
    old = data["Week"] < dates[9]
    return data[old], data[~old]


def test_many_short_series_get_a_range(tmp_path):
    past, later = _short(60)
    result = _run(past, 4, models=["naive"])
    assert result.settings.calibration_windows == 0
    line = "The range rests on 240 errors from a single past date."
    assert _section(str(result), "Please check")[0].startswith(line)
    table = result.forecast.merge(later, on=["Week", "Store"])
    assert table["Sales"].between(table["low"], table["high"]).mean() > 0.7
    # Two weeks differ with a spread of 10 times the root of 2, and 80% of a
    # normal error is within 1.28 of it. The range is a little wider.
    width = (table["high"] - table["low"]).mean()
    assert 1.17 < width / (2 * 1.2816 * 14.142) < 1.34
    again = advanced(past, result.settings)
    pd.testing.assert_frame_equal(again.forecast, result.forecast)
    # Whole numbers as dates and a column that is named low change nothing.
    count = past["Week"].rank(method="dense").astype(int)
    table = past.assign(Week=count).rename(columns={"Store": "low"})
    names = {"target": "Sales", "date": "Week", "series": ["low"]}
    other = _run(table, 4, **names, models=["naive"])
    assert _section(str(other), "Please check")[0].startswith(line)
    np.testing.assert_allclose(
        other.forecast.iloc[:, -3:], result.forecast.iloc[:, -3:]
    )
    openpyxl = pytest.importorskip("openpyxl")
    book = write_excel(tmp_path / "run.xlsx", result)
    cells = openpyxl.load_workbook(book)["Summary"]["A"]
    words = "The range of the total adds up the ranges of all series"
    assert any(str(cell.value).startswith(words) for cell in cells)


def test_short_series_that_grow_say_so():
    past = _short(60)[0]
    week = past["Week"].rank(method="dense")
    result = _run(past.assign(Sales=100 * week), 4, models=["naive"])
    table = result.forecast
    assert (table["low"] == table["forecast"]).all()
    lines = _section(str(result), "Please check")
    assert lines[1].startswith("240 of 240 past forecasts were too low, by 250")


def test_few_short_series_get_no_range():
    result = _run(_short(20)[0], 4, models=["naive"])
    assert result.forecast[["low", "high"]].isna().all(axis=None)
    line = "The history is too short for a range around the forecast"
    assert _section(str(result), "Please check") == [line]
