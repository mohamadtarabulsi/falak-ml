# SPDX-License-Identifier: SUL-1.0
"""Tests for running a new model beside the live one."""

import sqlite3

import numpy as np
import pandas as pd
import pytest
from scipy import integrate
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast import _always_valid
from falak_ml.forecast import _trial_report
from falak_ml.forecast import live_predictor

_DAYS = pd.date_range("2024-01-01", periods=120)


def _follow(gains, horizon=1, **options):
    dates = np.arange(len(gains))
    options = {"confidence": 0.95, "limit": 1000, **options}
    return _always_valid.follow(
        gains, dates, dates + horizon - 1, shared=horizon - 1, **options
    )


def _shared_errors(rng, dates, horizon):
    """Averages noise over a window, as overlapping forecasts do."""
    noise = rng.normal(size=dates + horizon - 1)
    return np.convolve(noise, np.ones(horizon) / horizon, mode="valid")


def test_evidence_equals_a_numerical_bet():
    gains = np.random.default_rng(1).normal(0.3, 1, 40)
    result = _follow(gains)
    count, waves = 40, int(0.41 * 40 ** (2 / 3))
    grid = np.pi * (np.arange(count) + 0.5) / count
    slow = [
        np.sqrt(2 / count) * sum(gains * np.cos(grid * wave))
        for wave in range(1, waves + 1)
    ]
    error = np.sqrt(np.mean(np.square(slow)) / count)
    chance = stats.t.cdf(gains.mean() / error, waves)
    total = stats.norm.ppf(chance) * np.sqrt(count)
    for sign, side in ((1, result.switch), (-1, result.keep)):
        grown = integrate.quad(
            lambda gain, sign=sign: 2
            * stats.norm.pdf(gain, scale=np.sqrt(0.02))
            * np.exp(sign * gain * total - count * gain**2 / 2),
            0,
            np.inf,
        )[0]
        expected = max(np.log(grown) / np.log(20), 0)
        assert side[-1] == pytest.approx(expected, rel=1e-6)
    assert (result.switch[:7] == 0).all() and result.switch[7:].any()


def test_equal_models_rarely_win_although_you_look_every_day():
    rng = np.random.default_rng(2)
    wins = naive = 0
    for _ in range(150):
        gains = _shared_errors(rng, 70, 5)
        wins += (_follow(gains, 5).switch >= 1).any()
        counts = np.arange(20, 71)
        errors = [gains[:n].std(ddof=1) / np.sqrt(n) for n in counts]
        means = gains.cumsum()[counts - 1] / counts
        naive += (means > 1.645 * np.array(errors)).any()
    assert wins <= 0.05 * 150
    assert naive >= 0.4 * 150


def test_finds_a_real_gain_and_a_real_loss():
    rng = np.random.default_rng(3)
    for sign, side in ((1, "switch"), (-1, "keep")):
        answers = [
            _follow(rng.normal(sign * 0.8, 1, 100)).answer for _ in range(20)
        ]
        assert all(answer and answer[0] == side for answer in answers)
        assert np.median([count for _, count in answers]) < 60


def test_estimates_the_dates_still_needed():
    rng = np.random.default_rng(5)
    ratios = []
    for _ in range(40):
        gains = rng.normal(0.6, 1, 200)
        result, final = _follow(gains[:30]), _follow(gains).answer
        if result.more and final[1] > 30:
            ratios.append((30 + result.more) / final[1])
    assert len(ratios) > 20
    assert 0.8 < np.median(ratios) < 1.25
    assert _follow(gains[:5]).more == 3
    assert _follow(gains[:40] - gains[:40].mean()).more is None
    assert _follow(np.ones(8)).answer == ("switch", 8)
    assert _follow(np.zeros(30)).more is None


@pytest.fixture(name="data", scope="module")
def _data():
    rng = np.random.default_rng(4)
    week = np.tile([0.0, 5, 10, 20, 15, 5, -10], 18)[:120]
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": _DAYS,
                "y": size + week + rng.normal(0, 1, 120),
            }
        )
        for name, size in (("a", 50), ("b", 80))
    )


def _fit(data, lag, **options):
    options = {"metric": "mae", **options}
    return forecast.Predictor(2, **options).fit(
        data[data["ds"] < _DAYS[40]],
        {"repeat": forecast.seasonal(lag)},
        windows=2,
    )


@pytest.fixture(name="models")
def _models(data):
    live = live_predictor.LivePredictor(_fit(data, 1))
    return live, _fit(data, 7)


def _run(trial, data, first, last):
    for day in _DAYS[first:last]:
        issued = trial.predict()
        trial.update(data[data["ds"] == day])
    return issued


def test_logs_both_models_and_finds_the_better_one(data, models, tmp_path):
    expected = models[0].weights
    options = {"replay": True, "confidence": 0.8}
    trial = forecast.ModelTrial(*models, tmp_path / "t.db", **options)
    issued = _run(trial, data, 40, 50)
    assert trial.report().decision == "wait"
    rows = trial.forecasts
    last = rows[rows["origin"] == _DAYS[49]]
    np.testing.assert_array_equal(last["live"], issued["prediction"])
    assert last["actual"].notna().tolist() == [True, False] * 2
    assert trial.live is models[0] and models[0].weights == expected

    # Restarting from saved models and the same file loses nothing.
    models[0].save(tmp_path / "live.falak")
    models[1].save(tmp_path / "new.falak")
    trial = forecast.ModelTrial(
        live_predictor.LivePredictor.load(tmp_path / "live.falak"),
        forecast.Predictor.load(tmp_path / "new.falak"),
        tmp_path / "t.db",
        **options,
    )
    _run(trial, data, 50, 62)
    report = trial.report()
    assert report.decision == "switch" and report.more_dates == 0
    assert "Switch to the new model" in report.verdict
    known = trial.forecasts.dropna(subset=["actual"])
    known = known[known["origin"] < _DAYS[61]]
    for side in ("live", "candidate"):
        errors = (known[side] - known["actual"]).abs()
        np.testing.assert_allclose(
            report.table[side], errors.groupby(known["origin"]).mean()
        )
    ratio = report.table["candidate"].sum() / report.table["live"].sum()
    assert report.gain == pytest.approx(1 - ratio)
    assert report.dates == len(report.table) == 21


def _rows(start, values, column="prediction", periods=1):
    ids = [f"s{number}" for number in range(len(values))]
    dates = pd.date_range(start, periods=periods)
    return pd.DataFrame(
        [
            (name, date, value)
            for name, value in zip(ids, values)
            for date in dates
        ],
        columns=["unique_id", "ds", column],
    )


def _outside(path, **options):
    options = {"freq": "D", "min_gain": 0.0, **options}
    return forecast.ModelTrial("Excel", "Falak", path, **options)


def test_the_clock_decides_which_forecasts_count(tmp_path):
    trial = _outside(tmp_path / "t.db")
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    for days in (-1, 0, 5):
        date = today + pd.Timedelta(days=days)
        trial.record(_rows(date, [1, 2]), _rows(date, [2, 3]))
        trial.observe(_rows(date, [2, 3], "y"))
    assert trial.forecasts["late"].tolist() == [True] * 2 + [False] * 4
    report = trial.report()
    assert report.dates == 2 and report.gain == 1
    assert report.notes[0].startswith("1 forecast date logged after")
    assert not any("replay" in note for note in report.notes)
    times = pd.to_datetime(trial.forecasts["time"])
    assert (pd.Timestamp.now("UTC") - times).max() < pd.Timedelta(minutes=1)


def test_one_table_can_hold_many_dates(tmp_path):
    # Each day forecasts itself and the next, so every date appears twice.
    old = pd.concat(
        [
            _rows(day + pd.Timedelta(days=ahead), [1, 2 + ahead]).assign(
                origin=day
            )
            for day in pd.date_range("2024-01-01", periods=5)
            for ahead in (0, 1)
        ]
    )
    new = old.assign(prediction=lambda rows: rows["prediction"] / 2)
    trial = _outside(tmp_path / "all.db", replay=True)
    trial.record(old, new.sample(frac=1, random_state=0))
    single = _outside(tmp_path / "single.db", replay=True)
    for _, day in old.groupby("origin"):
        single.record(day, day.assign(prediction=day["prediction"] / 2))
    pd.testing.assert_frame_equal(
        trial.forecasts.drop(columns="time"),
        single.forecasts.drop(columns="time"),
    )
    with pytest.raises(ValueError, match="need the same dates in origin"):
        trial.record(old, new[new["origin"] > new["origin"].min()])
    twice = old["origin"].astype(str) + old["ds"].astype(str)
    with pytest.raises(ValueError, match="origin start with the same ds"):
        trial.record(old.assign(origin=twice), new.assign(origin=twice))


def test_refuses_forecasts_after_outcomes_and_every_edit(tmp_path):
    path = tmp_path / "t.db"
    trial = _outside(path, replay=True)
    trial.record(_rows("2024-01-01", [1, 2]), _rows("2024-01-01", [2, 3]))
    trial.record(_rows("2024-01-01", [1, 2]), _rows("2024-01-01", [2, 3]))
    assert len(trial.forecasts) == 2
    with pytest.raises(ValueError, match="another forecast for 2024-01-01"):
        trial.record(_rows("2024-01-01", [1, 2]), _rows("2024-01-01", [2, 4]))
    trial.observe(_rows("2024-01-01", [1, 1], "y"))
    trial.observe(_rows("2024-01-01", [1, 1], "y"))
    with pytest.raises(ValueError, match="s1 on 2024-01-01 was recorded as 1 "):
        trial.observe(_rows("2024-01-01", [1, 5], "y"))
    trial.observe(_rows("2024-01-02", [1, 1], "y"))
    with pytest.raises(ValueError, match="s0 on 2024-01-02 is already"):
        trial.record(_rows("2024-01-02", [1, 2]), _rows("2024-01-02", [2, 3]))
    with sqlite3.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="only accepts new"):
            connection.execute("UPDATE trial SET body = '{}' WHERE id = 2")
        connection.execute("DROP TRIGGER keep_values")
        connection.execute(
            "UPDATE trial SET body = replace(body, '3.0', '1.0') WHERE id = 2"
        )
    connection.close()
    with pytest.raises(ValueError, match="Entry 2 of .* was changed"):
        trial.report()


def test_a_date_counts_once_every_outcome_is_known(tmp_path):
    trial = _outside(tmp_path / "t.db", replay=True)
    for day in _DAYS[:12]:
        trial.record(_rows(day, [1, 9]), _rows(day, [2, 9.5]))
    for day in _DAYS[[*range(1, 12), 0]]:
        # The second series has no outcome on the third day, and none will come.
        second = np.nan if day == _DAYS[2] else 10
        trial.observe(_rows(day, [3], "y"))
        if day != _DAYS[5]:
            trial.observe(_rows(day, [3, second], "y"))
    report = trial.report()
    expected = [*range(1, 5), *range(6, 12), 0]
    assert report.table["origin"].tolist() == list(_DAYS[expected])
    np.testing.assert_allclose(report.table["live"].iloc[:2], [1.5, 2])
    waiting = "1 forecast date waiting for outcomes, starting with s1 on "
    assert report.notes[-1] == waiting + "2024-01-06."


@pytest.mark.parametrize("least,answer", [(0.0, "switch"), (0.1, "keep")])
def test_a_switch_must_be_worth_it(tmp_path, least, answer):
    trial = _outside(tmp_path / "t.db", min_gain=least, replay=True)
    gains = 0.5 + np.random.default_rng(6).normal(0, 0.1, 25)
    for day, gain in zip(_DAYS, gains):
        trial.record(_rows(day, [10]), _rows(day, [10 - gain]))
        trial.observe(_rows(day, [0], "y"))
    report = trial.report()
    assert report.decision == answer
    assert report.gain == pytest.approx(gains.mean() / 10)
    asked = "less than the 10% you asked for" if least else "more than zero"
    assert report.verdict.endswith(f"the gain is {asked}.")


def test_a_broken_new_model_never_stops_the_live_one(data, models, tmp_path):
    live, new = models
    alone = live_predictor.LivePredictor(_fit(data, 1))
    trial = forecast.ModelTrial(live, new, tmp_path / "t.db", replay=True)
    _run(trial, data, 40, 42)
    new.predict = None
    with pytest.warns(UserWarning, match="No forecast from the new model"):
        issued = trial.predict()
    alone.update(data[data["ds"].between(_DAYS[40], _DAYS[41])])
    pd.testing.assert_frame_equal(issued, alone.predict())
    del new.predict
    new.update(data[data["ds"] == _DAYS[42]])
    with pytest.warns(UserWarning, match="trial.candidate.update"):
        trial.update(data[data["ds"] == _DAYS[42]])
    trial.predict()
    _, stuck = trial.update(data[data["ds"] == _DAYS[43]]), new.origin
    live.update(data[data["ds"] == _DAYS[44]])
    with pytest.warns(UserWarning, match=f"still forecasts from {stuck:%F}"):
        trial.predict()
    rows = trial.forecasts
    failed = rows[rows["failed"].notna()]
    assert set(failed["origin"]) == {_DAYS[42], _DAYS[45]}
    np.testing.assert_array_equal(failed["live"], failed["candidate"])
    assert "2 forecast dates without a new forecast" in " ".join(
        trial.report().notes
    )


def test_keeps_the_rules_of_the_first_day(data, models, tmp_path):
    path = tmp_path / "t.db"
    _outside(path)
    for name, value in (("min_gain", 0.05), ("replay", True), ("freq", "h")):
        with pytest.raises(ValueError, match=f"started with {name}="):
            _outside(path, **{name: value})
    with pytest.raises(ValueError, match="candidate='Falak', not 'candidate'"):
        forecast.ModelTrial(*models, path)
    other = tmp_path / "trials.db"
    forecast.TrialLog(other)
    with pytest.raises(ValueError, match="already holds other records"):
        _outside(other)
    (tmp_path / "text.db").write_text("not a database " * 99, encoding="utf-8")
    with pytest.raises(ValueError, match="as a log"):
        _outside(tmp_path / "text.db")

    # A live model trained again has another seasonal scale.
    scaled = [_fit(data, lag, metric="mase") for lag in (1, 7)]
    trial = forecast.ModelTrial(*scaled, tmp_path / "scaled.db", replay=True)
    _run(trial, data, 40, 43)
    before = trial.report().table
    data = data.assign(y=data["y"] * np.where(data["ds"] < _DAYS[30], 1, 0.5))
    again = [_fit(data, lag, metric="mase") for lag in (1, 7)]
    trial = forecast.ModelTrial(*again, tmp_path / "scaled.db", replay=True)
    pd.testing.assert_frame_equal(trial.report().table, before)


def test_compares_with_a_function(data, models, tmp_path):
    def squared(rows):
        return (rows["prediction"] - rows["actual"]) ** 2

    trial = forecast.ModelTrial(
        *models, tmp_path / "t.db", metric=squared, replay=True
    )
    _run(trial, data, 40, 43)
    rows = trial.forecasts
    first = rows[rows["origin"] == _DAYS[40]]
    assert trial.report().table["live"].iat[0] == pytest.approx(
        ((first["live"] - first["actual"]) ** 2).mean()
    )
    with pytest.raises(ValueError, match="started with metric="):
        forecast.ModelTrial(
            *models,
            tmp_path / "t.db",
            metric=lambda rows: rows["actual"],
            replay=True,
        )


def test_says_what_to_fix(data, models, tmp_path):
    path = tmp_path / "t.db"
    live, new = models
    ahead = _fit(data, 7).update(data[data["ds"] == _DAYS[40]])
    longer = forecast.Predictor(3).fit(
        data[data["ds"] < _DAYS[40]], {"repeat": forecast.seasonal(1)}
    )
    for models_, options, message in (
        ((live, ahead), {}, "Update one of them first"),
        ((live, longer), {}, "Both models need the same horizon, not 2 and 3"),
        ((live, new), {"freq": "D"}, "freq comes from the predictor"),
        (("Excel", "Falak"), {}, "Pass freq"),
        ((live, new), {"min_gain": 1}, "min_gain must be at least 0"),
        ((live, new), {"confidence": 0.4}, "confidence must be at least 0.5"),
        (("Excel", new), {"metric": "mase"}, "mase needs training history"),
    ):
        with pytest.raises(ValueError, match=message):
            forecast.ModelTrial(*models_, path, **options)
    with pytest.raises(TypeError, match="Expected a fitted Predictor"):
        forecast.ModelTrial(live, None, path)
    trial = forecast.ModelTrial("Excel", new, path)
    for call in (trial.predict, lambda: trial.update(data)):
        with pytest.raises(ValueError, match="Excel runs elsewhere"):
            call()
    good = _rows(_DAYS[0], [1, 2])
    for bad, message in (
        (good[:1], "Only one covers s1 on 2024-01-01"),
        (pd.concat([good, good]), "one prediction per series and date: s0"),
        (good.assign(prediction=np.nan), "a prediction for every series"),
        (good.drop(columns="ds"), "Expected rows with ds and prediction"),
    ):
        with pytest.raises(ValueError, match=message):
            trial.record(good, bad)
    with pytest.raises(ValueError, match="finite numbers in y"):
        trial.observe(_rows(_DAYS[0], [np.inf], "y"))


def test_words_for_a_wait():
    waits = {
        0.5: "12 hours",
        1: "24 hours",
        9: "9 days",
        21: "3 weeks",
        120: "4 months",
        7 * 2: "2 weeks",
    }
    for days, text in waits.items():
        number, unit = text.split()
        assert _trial_report.wait(days) == f"{number} more {unit}"
    assert _trial_report.wait(1 / 24) == "1 more hour"
