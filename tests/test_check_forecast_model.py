# SPDX-License-Identifier: SUL-1.0
"""Each check of a finished forecaster must catch the fault it is named for."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import checks
from falak_ml import forecast


def sales(items: int = 5, days: int = 160, seed: int = 0) -> pd.DataFrame:
    """Weekly sales with noise of 8 percent of each item's level."""
    random = np.random.default_rng(seed)
    parts = []
    for item in range(items):
        level = 50.0 * (item + 1)
        week = 1 + 0.3 * np.sin(2 * np.pi * np.arange(days) / 7)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": f"item {item}",
                    "ds": pd.date_range("2025-01-01", periods=days, unit="ns"),
                    "y": level * (week + random.normal(0, 0.08, days)),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def weekly(history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Forecasts the average of the last six same weekdays, with ranges."""
    parts = []
    for item, group in future.groupby("unique_id", sort=False):
        past = history.loc[history["unique_id"] == item, "y"].to_numpy()[-42:]
        week = np.nanmean(past.reshape(6, 7), axis=0)
        noise = np.nanstd(past - np.tile(week, 6)) * np.sqrt(7 / 6 * 6 / 5)
        middle = np.resize(week, len(group))
        parts.append(
            group[["unique_id", "ds"]].assign(
                prediction=middle,
                lower=middle - 1.2816 * noise,
                upper=middle + 1.2816 * noise,
            )
        )
    return pd.concat(parts)


@pytest.fixture(name="history", scope="module")
def fixture_history():
    return sales()


def line(model, history, name, **options):
    found = checks.check_model(model, history, checks=[name], **options)
    assert found.task == "forecast"
    return found.table.iloc[0]


def changed(**columns):
    """Returns the good model with some columns changed by functions."""

    def model(history, future):
        found = weekly(history, future)
        return found.assign(
            **{name: change(found) for name, change in columns.items()}
        )

    return model


def test_good_forecaster_passes_every_check(history):
    before = history.copy(deep=True)
    found = checks.check_model(weekly, history, horizon=7)
    assert found.failures == [], found.report()
    assert set(found.table["name"]) == set(checks.checks("forecast")["name"])
    pd.testing.assert_frame_equal(history, before)


def test_only_earlier_values_reach_the_model(history):
    """Compares every question with a hand-made cut of the history."""
    asked = []

    def spy(past, future, *, freq):
        asked.append((past, future, freq))
        return weekly(past, future)

    checks.check_model(spy, history, horizon=5, windows=9, checks=["answers"])
    dates = np.sort(history["ds"].unique())
    asked.sort(key=lambda item: item[1]["ds"].min())
    for index, (past, future, freq) in enumerate(asked):
        start = dates[len(dates) - 5 * (9 - index)]
        assert freq == "D"
        assert future["ds"].min() == start
        assert future.groupby("unique_id").size().eq(5).all()
        expected = history[history["ds"] < start].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            past[["unique_id", "ds", "y"]].reset_index(drop=True), expected
        )


def test_functions_may_take_a_horizon_and_return_an_array(history):
    def last_week(past, horizon):
        week = past.groupby("unique_id", sort=False)["y"]
        return np.concatenate([item.to_numpy()[-horizon:] for _, item in week])

    found = line(last_week, history, "baseline", horizon=7)
    assert found["status"] == "fail"
    assert "The forecasts are that guess" in found["finding"]


def test_answers_counts_blanks(history):
    model = changed(
        prediction=lambda rows: rows["prediction"].where(
            rows["unique_id"] != "item 0"
        )
    )
    found = line(model, history, "answers", horizon=7, windows=10)
    assert found["status"] == "fail"
    assert found["finding"].startswith("70 of 350 forecasts from 10 past dates")


def test_baseline_needs_to_beat_both_guesses(history):
    model = changed(prediction=lambda rows: rows["prediction"] * 0 + 150)
    found = line(model, history, "baseline")
    assert found["status"] == "fail"
    assert "Against the last known value: " in found["finding"]
    assert "Against last week: " in found["finding"]


def test_leaks_finds_a_model_that_stored_the_answers(history):
    truth = history.set_index(["unique_id", "ds"])["y"]

    def cheat(past, future):
        del past
        index = pd.MultiIndex.from_frame(future[["unique_id", "ds"]])
        return future.assign(prediction=truth.reindex(index).to_numpy() * 1.001)

    found = line(cheat, history, "leaks")
    assert found["status"] == "fail"
    assert "training" in found["next_step"]


def test_leaks_finds_an_input_that_repeats_the_target(history):
    data = history.assign(plan=history["y"] * 2 + 1)
    found = line(weekly, data, "leaks", known=["plan"])
    assert found["status"] == "fail"
    assert "'plan'" in found["finding"]
    data["plan"] = np.random.default_rng(9).normal(size=len(data))
    assert line(weekly, data, "leaks", known=["plan"])["status"] == "pass"


def test_bias_and_ranges(history):
    high = changed(prediction=lambda rows: rows["prediction"] * 1.1)
    found = line(high, history, "bias")
    assert found["status"] == "fail" and "too high" in found["finding"]
    narrow = changed(
        lower=lambda rows: rows["prediction"] - 2,
        upper=lambda rows: rows["prediction"] + 2,
    )
    found = line(narrow, history, "ranges")
    assert found["status"] == "fail" and "too narrow" in found["finding"]


def test_groups_name_the_item_that_goes_wrong(history):
    model = changed(
        prediction=lambda rows: rows["prediction"].where(
            rows["unique_id"] != "item 3", 100
        )
    )
    found = line(model, history, "groups", horizon=7)
    assert found["status"] == "fail"
    assert "item 3" in found["finding"] and "item 2" not in found["finding"]


def test_latest_finds_a_model_that_fades(history):
    start = history["ds"].max() - pd.Timedelta(42, "D")

    def fading(past, future):
        found = weekly(past, future)
        late = found["ds"] > start
        return found.assign(
            prediction=found["prediction"].where(
                ~late, found["prediction"] * 1.35
            )
        )

    assert line(fading, history, "latest")["status"] == "fail"


def test_future_finds_something_kept_between_calls(history):
    kept = {"largest": 0.0}

    def model(past, future):
        kept["largest"] = max(kept["largest"], past["y"].max() + len(past))
        found = weekly(past, future)
        return found.assign(prediction=found["prediction"] + kept["largest"])

    found = line(model, history, "future")
    assert found["status"] == "fail"
    assert "once the model has seen later values" in found["finding"]


def test_order_finds_answers_matched_by_position(history):
    levels = 50.0 * np.arange(1, 6)

    def model(past, future):
        del past
        size = len(future) // 5
        return future.assign(prediction=np.repeat(levels, size))

    assert line(model, history, "order")["status"] == "fail"


def test_noise_finds_a_lookup_table(history):
    stored = set(history["y"])

    def model(past, future):
        found = weekly(past, future)
        share = past["y"].isin(stored).mean()
        return found.assign(prediction=found["prediction"] * share)

    assert line(model, history, "noise")["status"] == "fail"


def test_units_finds_a_fixed_scale(history):
    model = changed(prediction=lambda rows: rows["prediction"].clip(upper=300))
    found = line(model, history, "units")
    assert found["status"] == "fail"
    assert "grams for kilograms" in found["finding"]


def test_dice_fail_only_the_check_that_names_them(history):
    random = np.random.default_rng(0)
    dice = changed(
        prediction=lambda rows: rows["prediction"]
        + random.normal(size=len(rows))
    )
    found = checks.check_model(
        dice,
        history,
        checks=["repeat", "future", "order", "noise", "units"],
    )
    assert found.failures == ["repeat"]


def test_repeat_finds_a_model_that_changes_the_history(history):
    def careless(past, future):
        found = weekly(past, future)
        past["y"] = 0.0
        return found

    found = line(careless, history, "repeat")
    assert "changes the table" in found["finding"]


def test_missing_and_speed(history):
    def strict(past, future):
        if past["y"].isna().any():
            raise ValueError("input contains NaN")
        return weekly(past, future)

    found = line(strict, history, "missing")
    assert found["status"] == "fail"
    assert "input contains NaN" in found["finding"]
    blank = line(
        lambda past, future: future.assign(
            prediction=(
                past.groupby("unique_id")["y"].sum(min_count=1).iloc[0]
                if past["y"].notna().all()
                else np.nan
            )
        ),
        history,
        "missing",
    )
    assert "blank or absurd" in blank["finding"]
    assert line(weekly, history, "speed", slowest=1e-9)["status"] == "fail"


def test_a_fitted_predictor_is_tested_on_later_dates_only(history, tmp_path):
    cut = pd.Timestamp("2025-04-01")
    fitted = forecast.Predictor(horizon=7, freq="D").fit(
        history[history["ds"] < cut],
        models={"ridge": forecast.regression(lags=(1, 7))},
    )
    path = tmp_path / "forecaster.falak"
    fitted.save(path)
    found = checks.check_model(path, history, trusted=True, windows=20)
    table = found.table.set_index("name")
    # 70 days from April on make ten weeks.
    assert "350 forecasts from 10 past dates" in table["finding"]["answers"]
    assert found.failures in (["missing"], [])
    assert table["status"]["units"] == "not checked"
    with pytest.raises(ValueError, match="Too few dates from 2025-04-01 on"):
        checks.check_model(fitted, history[history["ds"] < cut])


def test_training_rows_move_the_first_replayed_date(history):
    training = history[history["ds"] < "2025-05-01"]
    found = line(weekly, history, "answers", horizon=5, training=training)
    assert "from 8 past dates" in found["finding"]


def test_items_that_end_early_are_left_out_and_named(history):
    ended = (history["unique_id"] == "item 4") & (history["ds"] > "2025-03-01")
    late = (history["unique_id"] == "item 3") & (history["ds"] < "2025-02-01")
    found = line(weekly, history[~ended & ~late], "answers", horizon=7)
    assert found["status"] == "pass"
    assert "Left out 1 item that end early" in found["finding"]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"data": "drop y"}, "Expected the columns ds"),
        ({"horizon": 100}, "Too few dates to replay"),
        ({"known": ["promo"]}, "No column 'promo'"),
        ({"checks": ["seen"]}, "No check .'seen'. for forecast"),
        ({"model": lambda past, future: future}, "column prediction"),
        ({"model": lambda past, future: [1, 2]}, "Expected 35 forecasts"),
        ({"model": pd.DataFrame({"ds": []})}, "check_forecasts"),
        ({"data": "gap"}, "Every item needs one row per D period"),
    ],
)
def test_wrong_inputs_say_what_to_do(change, message, history):
    data = {"drop y": history.drop(columns="y"), "gap": history.drop(index=9)}
    options = {"model": weekly, "horizon": 7, "task": "forecast", **change}
    options["data"] = data.get(options.get("data"), history)
    with pytest.raises(ValueError, match=message):
        checks.check_model(**options)
