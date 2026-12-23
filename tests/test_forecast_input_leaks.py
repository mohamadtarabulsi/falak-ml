# SPDX-License-Identifier: SUL-1.0
"""Tests inputs that repeat answers they could not have known."""

import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _leak_formulas


def _sales(ids: int = 4, days: int = 120, seed: int = 0) -> pd.DataFrame:
    """Simulates weekly demand with an honest input known a month ahead."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=days)
    week = np.sin(np.arange(days) * 2 * np.pi / 7)
    parts = []
    for index in range(ids):
        temp = rng.normal(20, 5, days)
        noise = rng.normal(0, 5, days)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": f"store-{index}",
                    "ds": dates,
                    "temp": temp,
                    "y": 100 + 20 * week + 2 * temp + noise,
                    "known_at": dates - pd.Timedelta(30, "D"),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _noise(frame: pd.DataFrame, scale: float) -> np.ndarray:
    """Draws repeatable errors as a share of the target's overall spread."""
    rng = np.random.default_rng(7)
    return rng.normal(scale=scale * frame["y"].std(), size=len(frame))


def _by_series(frame: pd.DataFrame, change) -> pd.Series:
    """Applies one change to every series and fills the edges with zero."""
    return frame.groupby("unique_id")["y"].transform(change).fillna(0.0)


_LEAKS = {
    "copy": (0, lambda f: f["y"]),
    "other units": (0, lambda f: 7 - 3 * f["y"]),
    "copy with noise": (0, lambda f: f["y"] + _noise(f, 0.01)),
    "logarithm": (0, lambda f: np.log(f["y"])),
    "tomorrow": (1, lambda f: _by_series(f, lambda y: y.shift(-1))),
    "next change": (1, lambda f: _by_series(f, lambda y: y.diff().shift(-1))),
    "three days ago": (-3, lambda f: _by_series(f, lambda y: y.shift(3))),
}


@pytest.mark.parametrize("name", _LEAKS)
def test_planted_leaks_are_found_at_their_offset(name):
    frame = _sales()
    ahead, leak = _LEAKS[name]
    frame["note"] = leak(frame)
    predictor = forecast.Predictor(7, known=["temp", "note"])
    found = predictor.check_inputs(frame)
    assert found["input"].tolist() == ["note"]
    assert found[["periods_ahead", "series", "checked"]].values.tolist() == [
        [ahead, 4, 4]
    ]
    exact = name not in ("copy with noise", "logarithm")
    assert (found["unexplained"].item() < 1e-6) == exact


def _weekly(values: pd.Series, name: str) -> pd.Series:
    """Repeats one figure on each of seven days, as in a weekly report."""
    week = np.arange(len(values)) // 7
    return values.groupby(week).transform(name)


_MIXES = {
    "average up to today": (0, lambda y: y.rolling(7).mean()),
    "average around today": (3, lambda y: y.rolling(7, center=True).mean()),
    "total of next week": (7, lambda y: y.shift(-7).rolling(7).sum()),
    "average of the calendar week": (6, lambda y: _weekly(y, "mean")),
    "average of two calendar weeks": (
        6,
        lambda y: (_weekly(y, "mean") + _weekly(y, "mean").shift(7)) / 2,
    ),
    "highest of the calendar week": (6, lambda y: _weekly(y, "max")),
    "gaps filled backward": (6, lambda y: _weekly(y, "last")),
}


@pytest.mark.parametrize("name", _MIXES)
def test_inputs_computed_from_later_targets_are_found(name):
    frame = _sales(days=200)
    ahead, leak = _MIXES[name]
    frame["note"] = _by_series(frame, leak)
    found = forecast.Predictor(7, known=["temp", "note"]).check_inputs(frame)
    assert found[["input", "match"]].values.tolist() == [["note", "combines"]]
    assert found[["periods_ahead", "series", "checked"]].values.tolist() == [
        [ahead, 4, 4]
    ]
    assert found["unexplained"].item() < 1e-6


def test_a_trace_of_the_answer_is_found():
    frame = _sales(days=200)
    frame["note"] = _by_series(frame, lambda y: 0.05 * y + 0.95 * y.shift(1))
    found = forecast.Predictor(7, known=["note"]).check_inputs(frame)
    assert found[["match", "periods_ahead"]].values.tolist() == [["repeats", 0]]


def test_past_averages_are_fair_once_released():
    frame = _sales(days=200)
    frame["trend"] = _by_series(frame, lambda y: y.shift(7).rolling(7).mean())
    week_ago = frame["ds"] - pd.Timedelta(7, "D")
    predictor = forecast.Predictor(7, known=["trend"])
    assert predictor.check_inputs(frame.assign(known_at=week_ago)).empty
    # A forecast a week ahead can't use the average of the last five days.
    frame["trend"] = _by_series(frame, lambda y: y.shift(2).rolling(5).mean())
    found = predictor.check_inputs(frame.assign(known_at=week_ago))
    assert found[["input", "match", "periods_ahead"]].values.tolist() == [
        ["trend", "combines", -2]
    ]


@pytest.mark.parametrize("figure", ("sum", "mean", "max", "last"))
def test_last_weeks_figure_is_fair_once_that_week_is_over(figure):
    frame = _sales(days=200)
    frame["last_week"] = _by_series(
        frame, lambda y: _weekly(y, figure).shift(7)
    )
    predictor = forecast.Predictor(7, known=["last_week"])
    day = frame.groupby("unique_id").cumcount() % 7
    week_end = frame["ds"] - pd.to_timedelta(day + 1, unit="D")
    assert predictor.check_inputs(frame.assign(known_at=week_end)).empty
    # Seven days before a week starts, the last one has just begun.
    week_ago = frame["ds"] - pd.Timedelta(7, "D")
    found = predictor.check_inputs(frame.assign(known_at=week_ago))
    assert found[["match", "periods_ahead", "series"]].values.tolist() == [
        ["combines", -1, 4]
    ]


def test_a_rounded_average_is_found_in_a_short_history():
    frame = _sales(days=60)
    frame["note"] = _by_series(
        frame, lambda y: y.rolling(3, center=True).mean()
    )
    frame["note"] = frame["note"].round(1)
    predictor = forecast.Predictor(7, known=["note"])
    assert predictor.check_inputs(frame)["periods_ahead"].item() == 1
    match = "'note' can be computed from several targets, up to the one 1 per"
    with pytest.warns(forecast.LeakageWarning, match=match):
        predictor.fit_single(frame, forecast.regression(lags=(1, 7)))


def _smooth(kind: str, early: int, change) -> pd.DataFrame:
    """Simulates smooth series with one input known some days early."""
    rng, day = np.random.default_rng(1), np.arange(300)
    dates = pd.date_range("2024-01-01", periods=300)
    parts = []
    for name in range(6):
        noise = rng.normal(size=300)
        if kind == "meter reading":
            wave = np.sin(2 * np.pi * day / 365 + rng.uniform(0, 6))
            y = np.cumsum(20 + 10 * wave + 3 * noise)
        else:
            growth = 1 + np.exp(-(day - rng.uniform(100, 200)) / 30)
            y = (1000 + 20000 / growth) * (1 + _WOBBLE[kind] * noise)
        part = pd.DataFrame({"unique_id": name, "ds": dates, "y": y})
        part["known_at"] = dates - pd.Timedelta(early, "D")
        parts.append(part.assign(note=change(part["y"])).dropna())
    return pd.concat(parts, ignore_index=True)


_WOBBLE = {"active users": 0.003, "steady growth": 0.0001}
_SMOOTH = ("meter reading", *_WOBBLE)


@pytest.mark.parametrize("kind", _SMOOTH)
@pytest.mark.parametrize("age", (7, 8, 14))
def test_an_old_value_of_a_smooth_series_is_fair(kind, age):
    predictor = forecast.Predictor(7, known=["note"])
    fair = _smooth(kind, age, lambda y: y.shift(age))
    assert predictor.check_inputs(fair).empty
    # A few values that were confirmed much later change nothing.
    first = fair["ds"].dt.day == 1
    released = fair["ds"].mask(first, fair["ds"].max())
    assert predictor.check_inputs(fair.assign(available_at=released)).empty


def test_the_newest_released_targets_match_a_plain_search():
    rng = np.random.default_rng(0)
    days = np.datetime64("2025-01-01") + np.arange(60)
    released = days + rng.integers(0, 12, 60)
    known = days - rng.integers(0, 5, 60)
    y = rng.normal(size=60)
    # pylint: disable-next=protected-access
    newest = _leak_formulas.Series(y, released, 7)._newest(known, 3)
    padded = np.append([np.nan] * 3, y)
    for row, time in enumerate(known):
        last = max(np.flatnonzero(released <= time), default=-1)
        expected = padded[[last + 3, last + 2, last + 1]]
        np.testing.assert_array_equal(newest[row], expected)


@pytest.mark.parametrize("kind", _SMOOTH)
def test_an_older_average_of_a_smooth_series_is_fair(kind):
    fair = _smooth(kind, 14, lambda y: y.shift(14).rolling(7).mean())
    assert forecast.Predictor(7, known=["note"]).check_inputs(fair).empty


@pytest.mark.parametrize("kind", _SMOOTH)
@pytest.mark.parametrize("weeks", (2, 3))
def test_an_older_weekly_total_of_a_smooth_series_is_fair(kind, weeks):
    fair = _smooth(kind, 0, lambda y: _weekly(y, "sum").shift(7 * weeks))
    day = fair.groupby("unique_id").cumcount() % 7
    age = pd.to_timedelta(day + 1 + 7 * (weeks - 1), unit="D")
    fair["known_at"] -= age
    assert forecast.Predictor(7, known=["note"]).check_inputs(fair).empty


@pytest.mark.parametrize("kind", _SMOOTH)
@pytest.mark.parametrize("early", (7, 14))
@pytest.mark.parametrize("name", ("average around today", "total of next week"))
def test_leaks_in_smooth_series_are_found(kind, early, name):
    frame = _smooth(kind, early, _MIXES[name][1])
    found = forecast.Predictor(7, known=["note"]).check_inputs(frame)
    assert found[["match", "series"]].values.tolist() == [["combines", 6]]


def _wave(rows: int, period: float, change) -> pd.DataFrame:
    """Simulates a slow wave with a note that is known a week early."""
    day = np.arange(rows + 30)
    noise = np.random.default_rng(rows).normal(0, 1e-4, len(day))
    y = 100 + 30 * np.sin(2 * np.pi * day / period) + 0.1 * day
    dates = pd.date_range("2025-01-01", periods=len(day))
    wave = pd.DataFrame({"ds": dates, "y": y * (1 + noise)})
    wave["known_at"] = dates - pd.Timedelta(7, "D")
    return wave.assign(note=change(wave["y"])).iloc[-rows:].dropna()


@pytest.mark.parametrize("rows", (36, 40, 43, 60, 90))
@pytest.mark.parametrize("period", (20, 45, 90))
def test_an_old_value_of_a_slow_wave_is_fair(rows, period):
    """The values of last week give nearly all later ones of a wave."""
    predictor = forecast.Predictor(7, known=["note"])
    for age in (7, 9):
        fair = _wave(rows, period, lambda y, age=age: y.shift(age))
        found = predictor.check_inputs(fair)
        assert not found["match"].isin(["repeats", "combines"]).any()
    # The value of the same day still says more than all of last week.
    leak = _wave(rows, period, lambda y: 2 * y)
    assert predictor.check_inputs(leak)["match"].tolist() == ["repeats"]


def test_an_average_that_ends_a_day_too_late_is_found():
    frame = _sales()
    frame["note"] = _by_series(frame, lambda y: y.shift(5).rolling(2).mean())
    frame["known_at"] = frame["ds"] - pd.Timedelta(7, "D")
    found = forecast.Predictor(3, known=["note"]).check_inputs(frame)
    assert found[["match", "periods_ahead"]].values.tolist() == [
        ["combines", -5]
    ]


def _roster(rng, period: int, changed: float) -> np.ndarray:
    """Repeats a staff plan with some shifts replaced at random."""
    plan = np.resize(rng.integers(5, 40, period), 400)
    swap = rng.random(400) < changed
    return np.where(swap, rng.integers(5, 40, 400), plan)


def _steps(rng) -> np.ndarray:
    """Keeps one of many prices for some days before it changes."""
    change = np.where(rng.random(400) < 0.25, np.arange(400), 0)
    return rng.integers(10, 60, 400)[np.maximum.accumulate(change)]


_TARGETS = {
    "sales": lambda rng: 100 + 9 * rng.normal(size=400).cumsum(),
    "counts": lambda rng: rng.poisson(9, 400),
    "sparse demand": lambda rng: rng.poisson(9, 400) * (rng.random(400) < 0.1),
    "rare counts": lambda rng: rng.poisson(0.5, 400),
    "ratings": lambda rng: rng.integers(1, 6, 400),
    "yes or no": lambda rng: rng.integers(0, 2, 400),
    "one or two": lambda rng: rng.integers(1, 3, 400),
    "price steps": _steps,
    "three prices": lambda rng: rng.choice([7.99, 9.99, 12.99], 400),
    "daily roster": lambda rng: _roster(rng, 24, 0.2),
    "weekly roster": lambda rng: _roster(rng, 7, 0.2),
    "two-week roster": lambda rng: _roster(rng, 14, 0.05),
}


def _noted(kind: str, change, early: int = 14, freq: str = "D"):
    """Simulates a target with one input made from it or beside it."""
    rng = np.random.default_rng(4)
    dates = pd.date_range("2024-01-01", periods=400 + early, freq=freq)
    parts = []
    for name in range(4):
        y = pd.Series(_TARGETS[kind](rng).astype(float))
        part = pd.DataFrame({"unique_id": name, "ds": dates[early:], "y": y})
        part = part.assign(known_at=dates[:-early], note=change(y, rng))
        parts.append(part.dropna())
    return pd.concat(parts, ignore_index=True)


def _blanked(share: float, fill):
    """Replaces some values, as when nobody filled in the form that day."""
    return lambda y, rng: y.mask(rng.random(400) < share, fill(y, rng))


@pytest.mark.parametrize("used", (0.2, 0.4))
def test_a_plan_with_work_on_free_days_is_fair(used):
    """Zeros of an honest plan are right on most free days."""
    frame = _noted("counts", lambda y, rng: y)
    free = np.arange(len(frame)) % 7 == 6
    frame["note"] = np.where(free, 0.0, frame["y"])
    kept = np.random.default_rng(5).random(len(frame)) < used
    frame["y"] = frame["y"].where(~free | kept, 0.0)
    assert forecast.Predictor(7, known=["note"]).check_inputs(frame).empty


_FILLS = {
    "zero": lambda y, rng: 0.0 * y,
    "last value": lambda y, rng: y.shift(1).bfill(),
}


@pytest.mark.parametrize("kind", ("sales", "counts"))
@pytest.mark.parametrize("fill", _FILLS)
@pytest.mark.parametrize("share", (0.02, 0.05, 0.1))
def test_a_copy_with_blank_days_is_found(kind, fill, share):
    frame = _noted(kind, _blanked(share, _FILLS[fill]))
    found = forecast.Predictor(7, known=["note"]).check_inputs(frame)
    assert found[["match", "periods_ahead", "series"]].values.tolist() == [
        ["repeats", 0, 4]
    ]
    assert found["unexplained"].item() < 0.2


def test_blank_days_are_found_in_a_roster_at_any_frequency():
    frame = _noted("daily roster", _blanked(0.05, _FILLS["zero"]), freq="h")
    predictor = forecast.Predictor(6, freq="h", known=["note"])
    assert predictor.check_inputs(frame)["series"].item() == 4


_FAIR = {
    "old value": lambda y, rng: y.shift(14),
    "unrelated flag": lambda y, rng: rng.integers(0, 2, 400).astype(float),
    "rare flag": lambda y, rng: (rng.random(400) < 0.1).astype(float),
    # Seven of eight days went as planned. The others had another number.
    "plan": _blanked(0.12, lambda y, rng: rng.permutation(y)),
}


@pytest.mark.parametrize("kind", _TARGETS)
@pytest.mark.parametrize("name", _FAIR)
def test_inputs_that_often_equal_the_target_are_fair(kind, name):
    frame = _noted(kind, _FAIR[name])
    assert forecast.Predictor(7, known=["note"]).check_inputs(frame).empty


@pytest.mark.parametrize(
    ("freq", "period"), (("D", 7), ("D", 14), ("h", 24), ("W-SUN", 52))
)
def test_a_repeating_plan_with_extra_shifts_is_fair(freq, period):
    rng = np.random.default_rng(6)
    turn = np.arange(400) % period
    plan = rng.integers(5, 40, period)[turn] * (turn % 7 > 0)
    # Somebody worked on some of the days off, which the plan has as zero.
    extra = (plan == 0) & (rng.random(400) < 0.3)
    dates = pd.date_range("2024-01-01", periods=430, freq=freq)
    frame = pd.DataFrame({"unique_id": "a", "ds": dates[30:], "plan": plan})
    frame["y"] = np.where(extra, rng.integers(5, 40, 400), plan)
    frame["known_at"] = dates[:-30]
    predictor = forecast.Predictor(6, freq=freq, known=["plan"])
    assert predictor.check_inputs(frame).empty


def test_a_plan_that_missed_only_steady_days_is_fair():
    def plan(y, rng):
        other = (y == y.shift(1)) & (rng.random(400) < 0.15)
        return y.mask(other, rng.permutation(y))

    frame = _noted("price steps", plan)
    assert forecast.Predictor(7, known=["note"]).check_inputs(frame).empty


def test_a_price_plan_without_the_late_changes_is_fair():
    frame = _noted("price steps", _blanked(0.12, _FILLS["last value"]))
    assert forecast.Predictor(7, known=["note"]).check_inputs(frame).empty


def test_inputs_without_the_rows_to_find_averages_are_listed():
    frame = _sales(days=35)
    frame["promo"] = (_noise(frame, 1) > 0).astype(float)
    predictor = forecast.Predictor(3, known=["temp", "promo"])
    found = predictor.check_inputs(frame)
    # Flags are never compared with averages.
    assert found.drop(columns="unexplained").values.tolist() == [
        ["temp", "not checked", 0, 0, 0]
    ]
    assert found["unexplained"].isna().all()
    # That is no sign of a leak, so nothing warns and no report fails.
    predictor.fit(frame, {"ridge": forecast.regression(lags=(1,))}, windows=1)
    report = predictor.trust_report(retrain=False)
    assert report.table["status"].iat[0] == "pass"
    longer = _sales(days=36).assign(promo=1.0)
    assert predictor.check_inputs(longer).empty


def test_an_input_that_came_out_last_has_nothing_to_hide():
    frame = _sales(days=35)
    nine_days_later = frame["ds"] + pd.Timedelta(9, "D")
    frame["known_at"] = nine_days_later.clip(upper=frame["ds"].max())
    assert forecast.Predictor(3, known=["temp"]).check_inputs(frame).empty


@pytest.mark.parametrize(
    ("freq", "rows"),
    (("W-SUN", 30), ("QS", 30), ("D", 36), ("MS", 46), ("h", 70)),
)
def test_the_rows_that_the_guide_asks_for(freq, rows):
    rng = np.random.default_rng(8)
    dates = pd.date_range("2000-01-01", periods=rows + 10, freq=freq)
    frame = pd.DataFrame({"unique_id": "a", "ds": dates[9:]})
    frame["y"] = rng.normal(100, 5, rows + 1)
    frame["note"] = frame["y"].rolling(3, center=True, min_periods=1).mean()
    frame["known_at"] = dates[:-9]
    predictor = forecast.Predictor(2, freq=freq, known=["note"])
    matches = [
        predictor.check_inputs(frame.tail(count))["match"].item()
        for count in (rows - 1, rows, rows + 1)
    ]
    assert matches == ["not checked", "combines", "combines"]


def test_very_long_seasons_only_allow_a_test_of_block_totals():
    rng = np.random.default_rng(8)
    dates = pd.date_range("2025-01-01", periods=600, freq="5min")
    frame = pd.DataFrame({"unique_id": "a", "ds": dates})
    frame["y"] = rng.normal(100, 5, 600)
    frame["known_at"] = dates - pd.Timedelta(1, "D")
    frame["hour"] = frame.groupby(dates.floor("h"))["y"].transform("mean")
    frame["around"] = frame["y"].rolling(5, center=True, min_periods=1).mean()
    predictor = forecast.Predictor(6, freq="5min", known=["hour", "around"])
    found = predictor.check_inputs(frame)
    assert found[["input", "match", "checked"]].values.tolist() == [
        ["hour", "combines", 1],
        ["around", "not checked", 0],
    ]


@pytest.mark.parametrize("seed", range(5))
def test_honest_inputs_pass(seed):
    frame = _sales(seed=seed)
    frame["day"] = frame.groupby("unique_id").cumcount().astype(float)
    frame["random"] = _noise(frame, 1)
    frame["promo"] = (frame["random"] > frame["random"].median()).astype(float)
    # Accurate outside forecasts are legitimate inputs.
    frame["vendor"] = frame["y"] + _noise(frame, 0.3)
    names = ["temp", "day", "random", "promo", "vendor"]
    assert forecast.Predictor(7, known=names).check_inputs(frame).empty


def test_past_inputs_may_repeat_released_targets():
    frame = _sales()
    frame["same_day"] = frame["y"]
    frame["yesterday"] = _by_series(frame, lambda y: y.shift(1))
    frame["tomorrow"] = _by_series(frame, lambda y: y.shift(-1))
    names = ["same_day", "yesterday", "tomorrow"]
    found = forecast.Predictor(7, past=names).check_inputs(frame)
    assert found["input"].tolist() == ["tomorrow"]
    assert found["periods_ahead"].item() == 1


def test_known_time_decides_whether_a_lag_is_a_leak():
    frame = _sales()
    frame["last_week"] = _by_series(frame, lambda y: y.shift(7))
    predictor = forecast.Predictor(7, known=["last_week"])
    released = frame.assign(known_at=frame["ds"] - pd.Timedelta(7, "D"))
    assert predictor.check_inputs(released).empty
    early = frame.assign(known_at=frame["ds"] - pd.Timedelta(8, "D"))
    assert predictor.check_inputs(early)["periods_ahead"].item() == -7
    # The same feature leaks when each target is published two days late.
    published = frame["ds"] + pd.Timedelta(2, "D")
    late = released.assign(available_at=published.clip(upper=frame["ds"].max()))
    assert predictor.check_inputs(late)["periods_ahead"].item() == -7


def test_one_bad_series_is_counted():
    frame = _sales()
    bad = frame["unique_id"] == "store-2"
    frame["note"] = np.where(bad, frame["y"], _noise(frame, 1))
    found = forecast.Predictor(7, known=["note"]).check_inputs(frame)
    assert found[["series", "checked"]].values.tolist() == [[1, 4]]


def test_a_few_spikes_are_not_enough_evidence():
    frame = _sales()
    day = frame.groupby("unique_id").cumcount()
    frame["event"] = day.isin([30, 60]).astype(float)
    frame["y"] = 5 * frame["event"]
    assert forecast.Predictor(7, known=["event"]).check_inputs(frame).empty


def test_predictable_values_carry_no_answer():
    frame = _sales()
    day = frame.groupby("unique_id").cumcount()
    frame["cost"] = day.astype(float)
    frame["y"] = 4.0 * (day % 2)
    assert forecast.Predictor(2, known=["cost"]).check_inputs(frame).empty
    frame["y"] = frame["cost"]
    frame["cost"] *= day % 20 > 0
    assert forecast.Predictor(2, known=["cost"]).check_inputs(frame).empty


def test_a_flag_cannot_repeat_a_detailed_target():
    frame = _sales()
    day = frame.groupby("unique_id").cumcount()
    frame["open"] = (day % 3 > 0).astype(float)
    frame["y"] = frame["open"] * (500 + _noise(frame, 1))
    predictor = forecast.Predictor(2, known=["open"])
    assert predictor.check_inputs(frame).empty
    # The same flag is a copy when the target is yes or no.
    rng = np.random.default_rng(5)
    frame["open"] = rng.integers(0, 2, len(frame)).astype(float)
    frame["y"] = 1 - frame["open"]
    assert predictor.check_inputs(frame)["series"].item() == 4


def test_every_fit_warns():
    frame = _sales()
    frame["note"] = frame["y"]
    predictor = forecast.Predictor(7, known=["note", "temp"])
    recipe = forecast.regression(lags=(1, 7))
    levels = (0.1, 0.5, 0.9)
    match = "'note' almost repeats the target on the same date in 4 of 4 series"
    with pytest.warns(forecast.LeakageWarning, match=match) as caught:
        predictor.fit(frame, {"ridge": recipe}, windows=1)
    assert caught[0].filename == __file__
    with pytest.warns(forecast.LeakageWarning, match=match):
        predictor.fit_single(frame, recipe)
    with pytest.warns(forecast.LeakageWarning, match=match):
        predictor.fit_quantiles(
            frame.assign(y=frame["y"].where(frame["ds"] < "2025-04-24")),
            {"naive": forecast.baseline_quantiles(quantiles=levels)},
            windows=1,
        )


def test_the_warning_can_stop_a_fit():
    frame = _sales()
    frame["note"] = _by_series(frame, lambda y: y.shift(-2))
    predictor = forecast.Predictor(7, known=["note"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", forecast.LeakageWarning)
        with pytest.raises(forecast.LeakageWarning, match="2 periods later"):
            predictor.fit(frame, windows=1)
    assert not predictor.is_fit


def test_large_panels_use_an_even_sample():
    frame = _sales(ids=250, days=60)
    frame["note"] = frame["y"]
    found = forecast.Predictor(3, known=["note"]).check_inputs(frame)
    assert found["checked"].item() == 200


def test_short_history_and_missing_inputs_give_no_verdict():
    frame = _sales(days=15)
    frame["note"] = frame["y"]
    found = forecast.Predictor(3, known=["note"]).check_inputs(frame)
    assert found.empty and list(found) == [
        "input",
        "match",
        "periods_ahead",
        "series",
        "checked",
        "unexplained",
    ]
    assert forecast.Predictor(3).check_inputs(frame).empty


_LOOKUPS = {
    "today": (0, lambda y: y),
    "around today": (3, lambda y: y.rolling(7, center=True).mean()),
    "yesterday": (-1, lambda y: y.shift(1)),
    "last week": (None, lambda y: y.shift(7).rolling(7).mean()),
}


def _lookup(name: str) -> tuple:
    """Builds a date function that reads a table made from the target."""
    frame = _sales(ids=1, days=200)
    ahead, change = _LOOKUPS[name]
    table = change(frame.set_index("ds")["y"]).fillna(0.0)
    encoder = forecast.SequentialEncoder(
        custom={"level": lambda date: table.get(date.tz_localize(None), 0.0)}
    )
    return frame, ahead, encoder.wrap(forecast.regression(lags=(1, 7)))


@pytest.mark.parametrize("name", _LOOKUPS)
def test_a_date_function_cannot_hide_later_answers(name):
    frame, ahead, recipe = _lookup(name)
    predictor = forecast.Predictor(7)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predictor.fit_single(frame, recipe)
        predictor.fit(frame, {"mine": recipe}, windows=1)
        forecast.run(frame, {"mine": recipe}, horizon=7, windows=1)
        forecast.backtest(frame, {"mine": recipe}, horizon=7, windows=1)
    found = predictor.check_inputs(frame)
    status = predictor.trust_report(retrain=False).table["status"].iat[0]
    if ahead is None:
        assert not caught and found.empty and status == "pass"
        return
    assert found["input"].tolist() == ["time_level"]
    assert found["periods_ahead"].item() == ahead and status == "fail"
    assert [item.category for item in caught] == [forecast.LeakageWarning] * 4
    assert {item.filename for item in caught} == {__file__}


def test_a_failing_date_function_is_reported_by_training():
    def broken(date):
        raise KeyError(date)

    recipe = forecast.SequentialEncoder(custom={"level": broken}).wrap(
        forecast.regression(lags=(1, 7))
    )
    with pytest.raises(KeyError):
        forecast.Predictor(7).fit_single(_sales(), recipe).predict()


@pytest.mark.parametrize("role", ("known", "past"))
def test_comparing_models_warns_about_columns(role):
    frame = _sales(ids=1)
    frame["note"] = _by_series(frame, lambda y: y.shift(-1))
    options = dict(horizon=7, windows=1, **{role: ["note"]})
    models = {"ridge": forecast.regression(lags=(1, 7))}
    with pytest.warns(forecast.LeakageWarning, match="'note' .* 1 period lat"):
        forecast.backtest(frame, models, **options)


@pytest.mark.parametrize("rows", (21, 23, 24, 30))
def test_less_than_a_day_of_hours_can_be_compared(rows):
    """The usual season of the table can be longer than the table."""
    draw = np.random.default_rng(rows).normal(size=(2, rows))
    dates = pd.date_range("2025-01-01", periods=rows, freq="h")
    frame = pd.DataFrame({"ds": dates, "x": draw[0], "y": draw.sum(axis=0)})
    frame["known_at"] = dates[0] - pd.Timedelta(1, "D")
    recipe = forecast.regression(lags=[1], windows=(), ewm=(), calendar=False)
    result = forecast.backtest(
        frame, {"ridge": recipe}, horizon=2, windows=2, freq="h", known=["x"]
    )
    assert len(result) == 4
