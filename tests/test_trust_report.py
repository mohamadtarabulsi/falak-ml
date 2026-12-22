# SPDX-License-Identifier: SUL-1.0
"""Tests that the trust report passes sound models and fails broken ones."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from falak_ml import forecast
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _trust_checks as checks
from falak_ml.forecast import trial_log

_MODELS = {"ridge": forecast.regression(lags=(1, 2, 7))}
_WINDOWS = {"windows": 8, "calibration_windows": 8}


def _sales(ids: int = 4, days: int = 220, seed: int = 0) -> pd.DataFrame:
    """Simulates weekly demand with noise that carries over a day."""
    rng = np.random.default_rng(seed)
    day = np.arange(days)
    frames = []
    for number in range(ids):
        noise = rng.normal(size=days)
        noise[1:] += 0.5 * noise[:-1]
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"store-{number}",
                    "ds": pd.date_range("2025-01-01", periods=days),
                    "y": 20 + 4 * np.sin(2 * np.pi * day / 7) + noise,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _parts(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keeps the last week of each series apart."""
    test = frame.groupby("unique_id").tail(7)
    return frame.drop(test.index), test


def _lines(report) -> pd.DataFrame:
    return report.table.set_index("check")


@pytest.fixture(scope="module", name="fitted")
def _fitted():
    train, test = _parts(_sales())
    return forecast.Predictor(7).fit(train, _MODELS, **_WINDOWS), test


def test_a_sound_model_passes_every_check(fitted):
    predictor, test = fitted
    report = predictor.trust_report(test)
    assert report.table["check"].tolist() == [
        "Inputs were known in time",
        "Beats repeating the last value",
        "Beats repeating last week",
        "80% ranges hold",
        "Can't predict shuffled answers",
        "Same answer with another random seed",
        "Holds up on untouched data",
    ]
    assert set(report.table["status"]) == {"pass"}
    assert report.passed and not report.failures
    text = str(report)
    assert text.startswith("Trust report: 7 passed\n\nPASS ")
    assert "Next:" not in text


def test_the_figures_match_the_stored_forecasts(fitted):
    predictor, test = fitted
    found = _lines(predictor.trust_report(test, retrain=False))["finding"]
    rows = pd.concat(
        [
            predictor.validation_predictions(),
            predictor.calibration_predictions(),
        ]
    ).query("model == 'ensemble'")
    actual = _sales().set_index(["unique_id", "ds"])["y"]
    week_ago = pd.MultiIndex.from_arrays(
        [rows["unique_id"], rows["ds"] - pd.Timedelta(7, "D")]
    )
    error = (rows["actual"] - rows["prediction"]).abs()
    for check, guess in (
        ("Beats repeating the last value", rows["reference"].to_numpy()),
        ("Beats repeating last week", actual[week_ago].to_numpy()),
    ):
        share = 1 - error.mean() / (rows["actual"] - guess).abs().mean()
        assert found[check] == (
            f"Its mae is {share:.0%} lower over 16 forecast dates."
        )
    score = predictor.evaluate(test, models="ensemble")["mae"].item()
    assert f"error is {score:.4g}," in found["Holds up on untouched data"]


def test_what_was_not_checked_is_named():
    predictor = forecast.Predictor(7).fit(_sales(), _MODELS)
    report = predictor.trust_report(retrain=False)
    lines = _lines(report)
    assert lines["status"].tolist() == ["pass", *["not checked"] * 4]
    assert "3 forecast dates, too few" in lines["finding"].iloc[1]
    assert lines["next_step"].iloc[1] == "Call fit with windows=8 or more."
    advice = lines.loc["80% ranges hold", "next_step"]
    assert advice == "Call fit with calibration_windows=8 or more."
    assert "NOT CHECKED  80% ranges hold: 0 calibration dates" in str(report)
    # Following that advice is enough for the check to run.
    predictor.fit(_sales(), _MODELS, calibration_windows=8)
    lines = _lines(predictor.trust_report(retrain=False))
    assert lines.loc["80% ranges hold", "status"] == "pass"


def test_a_single_chosen_model_can_be_checked():
    predictor = forecast.Predictor(7)
    predictor.fit_single(_sales(), _MODELS["ridge"])
    lines = _lines(predictor.trust_report())
    assert "no past forecasts" in lines["finding"].iloc[1]
    assert lines.loc["Can't predict shuffled answers", "status"] == "pass"


def test_random_prices_do_not_beat_no_change():
    rng = np.random.default_rng(1)
    frame = _sales()
    steps = pd.Series(rng.normal(size=len(frame)))
    frame["y"] = 100 + steps.groupby(frame["unique_id"]).cumsum()
    predictor = forecast.Predictor(7).fit(frame, _MODELS, **_WINDOWS)
    report = predictor.trust_report(retrain=False)
    assert "Beats repeating the last value" in report.failures
    assert not report.passed


def test_short_histories_name_the_inputs_that_are_not_checked():
    data = _sales(ids=1, days=30).assign(
        x=np.random.default_rng(1).normal(size=30)
    )
    data["known_at"] = data["ds"] - pd.Timedelta(7, "D")
    predictor = forecast.Predictor(7, known=["x"])
    predictor.fit_single(data, forecast.regression(lags=(1,)))
    found = _lines(predictor.trust_report()).loc["Inputs were known in time"]
    assert found["status"] == "pass"
    assert "Too few rows to tell whether 'x' averages them" in found["finding"]


def test_an_input_with_the_answer_fails():
    frame = _sales()
    frame["note"] = frame["y"] * 2
    predictor = forecast.Predictor(7, known=["note"])
    frame["known_at"] = frame["ds"] - pd.Timedelta(30, "D")
    with pytest.warns(forecast.LeakageWarning):
        predictor.fit(frame, _MODELS)
    line = _lines(predictor.trust_report(retrain=False)).iloc[0]
    assert line["status"] == "fail" and "'note'" in line["finding"]


def test_a_new_level_fails_the_final_look(fitted):
    predictor, test = fitted
    moved = test.assign(y=test["y"] + 6)
    report = predictor.trust_report(moved, retrain=False)
    assert report.failures == ("Holds up on untouched data",)
    assert "NEXT" not in str(report) and "Next: Check what" in str(report)


def test_ranges_that_miss_too_often_fail(fitted):
    predictor, _ = fitted
    fit = predictor._fit  # pylint: disable=protected-access
    rows = fit.calibration.copy()
    # Outcomes drift further from the forecast on each date.
    date = pd.factorize(rows["origin"], sort=True)[0]
    rows["actual"] += 50 * date
    line = checks.ranges(dataclasses.replace(fit, calibration=rows))
    assert (line.status, line.finding) == (
        "fail",
        "They held 0% of outcomes on 7 dates.",
    )
    # One bad date in five could be bad luck, so it isn't called a failure.
    rows["actual"] = fit.calibration["actual"] + 50 * (date == 6)
    line = checks.ranges(dataclasses.replace(fit, calibration=rows))
    assert line.status == "not checked" and "bad luck" in line.finding
    assert line.next_step == "Call fit with calibration_windows=16 or more."


def test_a_model_that_sees_shuffled_answers_fails(fitted, monkeypatch):
    predictor, _ = fitted
    backtests = fitting._backtests  # pylint: disable=protected-access

    def peek(*args, **options):
        rows = backtests(*args, **options)
        blend = 0.7 * rows["prediction"] + 0.3 * rows["actual"]
        return rows.assign(prediction=blend)

    monkeypatch.setattr(fitting, "_backtests", peek)
    report = predictor.trust_report()
    assert report.failures == ("Can't predict shuffled answers",)


def test_shuffling_keeps_the_values_of_each_series():
    frame = _sales()
    mixed = checks._shuffle(frame)  # pylint: disable=protected-access
    assert (mixed["y"] != frame["y"]).mean() > 0.9
    for name, group in frame.groupby("unique_id"):
        values = mixed.loc[mixed["unique_id"] == name, "y"]
        np.testing.assert_array_equal(np.sort(values), np.sort(group["y"]))


@pytest.mark.parametrize("wrapped", (False, True))
def test_an_unstable_model_fails(wrapped):
    rng = np.random.default_rng(0)
    frame = _sales(ids=1)
    frame["y"] = rng.normal(size=len(frame))
    tree = DecisionTreeRegressor(max_features=1, random_state=0)
    model = forecast.regression(tree, lags=(1, 2, 7))
    if wrapped:
        dates = forecast.SequentialEncoder(calendar=("month",))
        model = dates.wrap(forecast.transform(model, differences=()))
    predictor = forecast.Predictor(7)
    predictor.fit(frame, {"tree": model})
    line = _lines(predictor.trust_report()).loc[
        "Same answer with another random seed"
    ]
    assert line["status"] == "fail"
    assert "Average several seeds" in line["next_step"]


def test_checks_add_no_trials(fitted, tmp_path):
    predictor, _ = fitted
    with trial_log.TrialLog(tmp_path / "trials.db") as log:
        predictor.trust_report()
        assert log.count == 0
        predictor.fit(_sales(), _MODELS)
    assert log.count == 1


def test_gaps_ended_series_and_a_saved_file(tmp_path):
    frame = _sales()
    gone = frame["unique_id"].eq("store-3") & frame["ds"].gt("2025-06-20")
    frame = frame[~gone].drop(index=[50, 51])
    predictor = forecast.Predictor(7, max_gap=3, keep_ended=True)
    predictor.fit(frame, _MODELS, **_WINDOWS)
    report = predictor.trust_report()
    assert not report.failures
    predictor.save(tmp_path / "model.falak")
    again = forecast.Predictor.load(tmp_path / "model.falak")
    pd.testing.assert_frame_equal(again.trust_report().table, report.table)


def test_a_report_needs_a_fit():
    with pytest.raises(ValueError, match="Call fit"):
        forecast.Predictor(7).trust_report()
