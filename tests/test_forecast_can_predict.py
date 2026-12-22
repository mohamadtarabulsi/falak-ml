# SPDX-License-Identifier: SUL-1.0
"""Tests for the judgment before training."""

import argparse
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml._commands import can_predict as command
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _early_tests
from falak_ml.forecast import _early_times
from falak_ml.forecast.can_predict import can_predict

DAYS, AHEAD = 300, 14


def _series(name: str, values, start="2024-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(values))
    return pd.DataFrame({"unique_id": name, "ds": dates, "y": values})


def _weekly(count: int, noise: float) -> pd.DataFrame:
    """Repeats a week with noise, so its average is the best forecast."""
    rng = np.random.default_rng(1)
    days = np.arange(DAYS)
    return pd.concat(
        [
            _series(
                f"weekly{place}",
                100
                + 30 * np.sin(2 * np.pi * (days + place) / 7)
                + rng.normal(0, noise, DAYS),
            )
            for place in range(count)
        ],
        ignore_index=True,
    )


@pytest.fixture(name="mixed", scope="module")
def fixture_mixed():
    rng = np.random.default_rng(2)
    noise = [
        _series(f"noise{place}", 100 + rng.normal(0, 10, DAYS))
        for place in range(2)
    ]
    late = "2024-10-01"
    data = pd.concat(
        [
            _weekly(5, 12.0),
            *noise,
            _series("flat", np.full(DAYS, 5.0)),
            _series("new", rng.normal(50, 5, 26), late),
        ],
        ignore_index=True,
    )
    return can_predict(data, AHEAD, times=False)


def test_planted_gain_lies_in_the_range():
    # Last week is off by two draws of noise, the average week by one, so the
    # best possible gain is 1 - 1 / sqrt(2), or 29%.
    found = can_predict(_weekly(8, 12.0), AHEAD, times=False)
    assert found.verdict == "yes"
    assert found.low < 1 - 1 / np.sqrt(2) < found.high
    assert found.report().startswith("Yes, probably ")
    assert "better than repeating last week" in found.report()


def test_random_walk_is_not_promised():
    rng = np.random.default_rng(4)
    walks = pd.concat(
        [
            _series(f"walk{k}", 100 + np.cumsum(rng.normal(0, 2, DAYS)))
            for k in range(8)
        ]
    )
    found = can_predict(walks, AHEAD, times=False)
    assert found.verdict in ("hard to beat", "maybe")
    assert found.low < 0.05
    assert set(found.table["reference"]) == {"the last value"}


def test_each_series_gets_its_own_verdict(mixed):
    verdicts = mixed.table.set_index("unique_id")["verdict"]
    assert (verdicts.filter(like="weekly") == "yes").all()
    assert (verdicts.filter(like="noise") == "noise").all()
    assert verdicts["flat"] == "constant"
    assert verdicts["new"] == "too short"
    text = mixed.report()
    assert "2 of 9 series look like noise" in text
    assert "1 of 9 series never changes. Repeat the value: flat." in text
    assert "1 of 9 series has too little history to test: new." in text


def test_missing_rows_are_counted_until_a_test_is_possible(mixed):
    row = mixed.table.set_index("unique_id").loc["new"]
    # 14 rows to learn from and 3 tests of 14 rows each.
    assert row["more_rows"] == 14 + 3 * 14 - 26
    assert row["answer"] == "Too little history: 30 more days needed."
    enough = _weekly(2, 12.0).groupby("unique_id").head(26 + 30)
    assert can_predict(enough, AHEAD, times=False).table["tested"].all()
    short = enough.groupby("unique_id").head(26 + 29)
    found = can_predict(short, AHEAD, times=False)
    assert found.verdict == "too short"
    assert found.report().startswith("Too little history: 1 more day needed")


def test_constant_data_needs_no_model():
    flat = _series("a", np.full(DAYS, 3.0))
    found = can_predict(flat, AHEAD, times=False)
    assert found.verdict == "constant"
    assert found.report().startswith("The values never change")


def test_errors_match_a_loop():
    data = _weekly(2, 12.0)
    task = _early_tests.Task(AHEAD, 7, {"freq": "D", "known": ()})
    sizes = data.groupby("unique_id").size()
    sample, dates = _early_tests.pick(data, sizes, task, 0)
    found = _early_tests.run(sample, dates, task)
    assert dates == 8
    for name, rows in data.groupby("unique_id"):
        values = rows["y"].to_numpy()
        scale = np.abs(values[7:] - values[:-7]).mean()
        for place in range(dates):
            start = DAYS - (dates - place) * AHEAD
            actual = values[start : start + AHEAD]
            last = np.tile(values[start - 7 : start], 2)
            errors = found.errors.loc[name].iloc[place]
            assert errors["seasonal"] * scale == pytest.approx(
                np.abs(actual - last).mean()
            )
            assert errors["naive"] * scale == pytest.approx(
                np.abs(actual - values[start - 1]).mean()
            )


def test_chosen_method_never_sees_the_date_it_is_scored_on():
    # On each date another method is perfect, so choosing with the scored
    # date would give no error at all.
    index = pd.MultiIndex.from_product(
        [["a"], [1, 2, 3]], names=["unique_id", "origin"]
    )
    errors = pd.DataFrame(
        {
            "naive": 5.0,
            "mean": 0.0,
            "x": [0.0, 9.0, 1.0],
            "y": [9.0, 0.0, 1.0],
        },
        index,
    )
    # pylint: disable-next=protected-access
    chosen = _early_tests._choose(errors, ["naive"])
    assert list(chosen) == [9.0, 9.0, 1.0]


def test_same_seed_same_answer(monkeypatch):
    monkeypatch.setattr(_early_tests, "SERIES", 3)
    data = _weekly(9, 12.0).groupby("unique_id").head(80)
    first = can_predict(data, AHEAD, times=False, seed=3)
    again = can_predict(data, AHEAD, times=False, seed=3)
    pd.testing.assert_frame_equal(first.table, again.table)
    assert first.table["tested"].sum() == 3
    assert "Based on 3 of 9 series" in first.report()


def test_times_grow_with_the_presets(monkeypatch):
    # Every model takes as long, because real times jump on a busy computer.
    def steady(horizon, options, data, models):
        del horizon, options
        rows = len(data)
        costs = {name: (rows / 100, rows / 1_000) for name in models}
        return rows, {**costs, "everything else": (0.0, 0.1)}

    monkeypatch.setattr(_early_times, "_run", steady)
    found = can_predict(_weekly(1, 12.0).head(120), 7)
    seconds = found.times.set_index(["run", "setting"])["seconds"]
    auto, seconds = seconds["auto"], seconds["Predictor"]
    assert list(auto.index) == ["fast", "balanced", "best"]
    assert auto["fast"] < auto["balanced"]
    # Automatic mode also measures the range on later dates.
    assert auto["fast"] > seconds["medium_quality"]
    assert list(seconds.index) == [
        "fast",
        "medium_quality",
        "high_quality",
        "best_quality",
    ]
    assert (seconds > 0).all()
    assert seconds["fast"] < seconds["medium_quality"] < seconds["high_quality"]
    assert "with quality balanced" in found.report()
    assert "preset" not in found.report()


def test_automatic_times_count_the_dates_of_automatic_mode():
    data = _weekly(2, 12.0).groupby("unique_id").head(150)
    plan = _auto_plan.Plan(fixed={})
    plan.put("horizon", 7, "")
    plan.put("season", 7, "")
    plan.put("freq", "D", "")
    _auto_plan.tests(plan, data)
    # pylint: disable-next=protected-access
    preset, dates, fits = _early_times._automatic("balanced", data, 7, 7)

    assert preset == "high_quality"
    assert dates == plan.values["windows"] + plan.values["calibration_windows"]
    assert plan.values["calibration_windows"] <= fits <= dates
    # The full report trains on 3 dates for shuffled answers and with 3 seeds.
    # pylint: disable-next=protected-access
    assert _early_times._automatic("best", data, 7, 7)[1] == dates + 6


def test_wrong_input_says_what_to_do():
    data = _weekly(1, 12.0)
    with pytest.raises(ValueError, match="horizon must be a positive"):
        can_predict(data, 0)
    with pytest.raises(ValueError, match="lacks the known inputs"):
        can_predict(data, AHEAD, known=["price"])
    with pytest.raises(ValueError, match="'price' must hold numbers"):
        can_predict(data.assign(price="cheap"), AHEAD, known=["price"])


def test_input_table_stays_as_it_is():
    data = _weekly(1, 12.0)
    data["y"] = data["y"].where(data.index != 5)
    before = data.copy()
    can_predict(data, AHEAD, times=False)
    pd.testing.assert_frame_equal(data, before)


def test_columns_can_be_named_and_periods_be_combined():
    data = _weekly(2, 12.0)
    halves = pd.concat([data.assign(y=data["y"] / 2, till=n) for n in (1, 2)])
    names = {"unique_id": "shop", "ds": "day", "y": "sales"}
    found = can_predict(
        halves.rename(columns=names).assign(price=2.0),
        AHEAD,
        target="sales",
        date="day",
        series="shop",
        times=False,
    )
    whole = can_predict(data, AHEAD, times=False)
    pd.testing.assert_frame_equal(found.table, whole.table)
    with pytest.raises(ValueError, match="Several columns could be"):
        can_predict(data.assign(first=1.0, second=2.0).drop(columns="y"), 14)


def _arguments(*words):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    return parser.parse_args([str(word) for word in words])


def test_command_writes_the_answer(tmp_path, capsys):
    data = _weekly(2, 12.0).groupby("unique_id").head(80)
    names = {"unique_id": "shop", "ds": "day", "y": "sales"}
    file = tmp_path / "sales.csv"
    data.rename(columns=names).to_csv(file, index=False)
    args = _arguments(file, "--horizon", "2 weeks", "--no-times")
    command.execute(args)
    folder = tmp_path / "sales-can-predict"
    text = (folder / "report.txt").read_text(encoding="utf-8")
    expected = can_predict(data, 14, times=False).report()
    read = (
        "Read 'day' as the date, 'sales' as the target, 'shop' as the series."
    )
    assert text == f"{expected}\n{read}\n"
    assert text in capsys.readouterr().out
    assert len(pd.read_csv(folder / "series.csv")) == 2
    with pytest.raises(ValueError, match="already exists"):
        command.execute(args)


def test_command_starts_without_pandas():
    code = (
        "import sys, falak_ml._commands.can_predict; "
        "sys.exit('pandas' in sys.modules)"
    )
    assert (
        subprocess.run([sys.executable, "-c", code], check=False).returncode
        == 0
    )
