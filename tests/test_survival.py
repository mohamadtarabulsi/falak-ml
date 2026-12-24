# SPDX-License-Identifier: SUL-1.0
"""Checks learning, predicting and explaining when something happens."""

import argparse
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import survival
from falak_ml._commands import time_to_event
from falak_ml.forecast import _input_leaks
from falak_ml.survival import cause_predictor

FAST = ["cox", "weibull"]


def _scale(calls, plan) -> np.ndarray:
    """Returns the typical life of customers, which calls shorten."""
    yearly = np.asarray(plan) == "yearly"
    return 30 * np.exp(-0.3 * np.asarray(calls) + 0.8 * yearly)


def _customers(count: int = 800, seed: int = 0) -> pd.DataFrame:
    """Draws customers who leave after a Weibull time or still pay."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "calls": rng.poisson(2, count),
            "plan": rng.choice(["monthly", "yearly"], count),
            "noise": rng.normal(size=count),
        }
    )
    lasts = _scale(frame["calls"], frame["plan"]) * rng.weibull(1.3, count)
    seen = rng.uniform(1, 48, count)
    frame["months"] = np.minimum(lasts, seen)
    frame["left"] = np.where(lasts <= seen, "yes", "no")
    return frame


@pytest.fixture(name="fitted", scope="module")
def _fitted() -> survival.SurvivalPredictor:
    predictor = survival.SurvivalPredictor("months", "left")
    return predictor.fit(_customers(3000), FAST, n_jobs=1)


NEW = pd.DataFrame(
    {"calls": [0, 5, 2], "plan": ["yearly", "monthly", "monthly"], "noise": 0.0}
)


def test_chances_match_the_curves_that_made_the_data(fitted):
    times = np.array([3.0, 12.0, 30.0])
    scale = _scale(NEW["calls"], NEW["plan"])
    truth = 1 - np.exp(-((times / scale[:, None]) ** 1.3))
    found = fitted.predict_chances(NEW, times)
    assert found.columns.tolist() == [3, 12, 30]
    np.testing.assert_allclose(found, truth, atol=0.06)


def test_typical_time_matches_the_true_median(fitted):
    found = fitted.predict_time(NEW)
    truth = _scale(NEW["calls"], NEW["plan"]) * np.log(2) ** (1 / 1.3)
    assert truth[0] > 48 and np.isnan(found.loc[0, "typical"])
    assert found.loc[0, "later_than"] == pytest.approx(48, abs=0.5)
    assert found.loc[0, "in_words"].startswith("later than 4")
    np.testing.assert_allclose(found["typical"][1:], truth[1:], rtol=0.15)
    assert found["later_than"][1:].isna().all()


def test_remaining_takes_the_time_so_far_into_account(fitted):
    rows = NEW.assign(months=[10.0, 10.0, 10.0], left=["no", "no", "yes"])
    found = fitted.remaining(rows, [6])[6]
    chances = fitted.predict_chances(rows, [10, 16])
    expected = 1 - (1 - chances[16]) / (1 - chances[10])
    np.testing.assert_allclose(found[:2], expected[:2], atol=0.01)
    assert np.isnan(found[2])
    assert (found[:2] != chances[16][:2]).all()


def test_remaining_leaves_chances_beyond_the_data_empty(fitted):
    rows = NEW.assign(months=[1.0, 40.0, 40.0], left="no")
    with pytest.warns(UserWarning, match="2 of 3 rows reach beyond"):
        found = fitted.remaining(rows, [12])
    assert found[12].isna().tolist() == [False, True, True]


def test_curves_start_near_one_and_never_rise(fitted):
    curves = fitted.curve(_customers(50, seed=5))
    assert curves.shape == (100, 50)
    assert curves.to_numpy().max() <= 1 and curves.to_numpy().min() >= 0
    assert (curves.diff().iloc[1:] <= 1e-7).all(axis=None)


def test_real_inputs_beat_the_same_curve_and_noise_does_not(fitted):
    board = fitted.leaderboard().set_index("model")
    assert board["brier"].idxmax() == "kaplan_meier"
    assert board.loc["cox", "concordance"] > 0.65
    assert board["weight"].sum() == pytest.approx(1)
    ranked = fitted.importance().set_index("input")["importance"]
    assert set(ranked.index[:2]) == {"calls", "plan"}
    assert ranked["noise"] < ranked["plan"] / 10
    factors = fitted.risk_factors().set_index("input")
    assert factors.loc["plan", ["safest", "riskiest"]].tolist() == [
        "yearly",
        "monthly",
    ]
    assert factors.loc["calls", "riskiest"] > factors.loc["calls", "safest"]


def test_calibration_compares_chances_with_what_happened(fitted):
    table = fitted.calibration([12], groups=4)
    assert table["rows"].sum() == 3000
    np.testing.assert_allclose(table["predicted"], table["happened"], atol=0.06)
    with pytest.raises(ValueError, match="tested only up to"):
        fitted.calibration([47.9])


def test_report_questions_no_honest_column(fitted):
    assert "Check this" not in fitted.report()


def test_report_names_the_data_the_gain_and_the_risks(fitted):
    text = fitted.report()
    assert "of 3,000 rows and not yet in" in text
    assert "beats giving every row the same curve" in text
    assert "Biggest risk factors" in text and "- noise" not in text


def test_report_advises_against_a_useless_model():
    data = _customers(400).assign(calls=0, plan="monthly")
    rng = np.random.default_rng(3)
    data["months"] = rng.permutation(data["months"])
    predictor = survival.SurvivalPredictor("months", "left")
    text = predictor.fit(
        data[["noise", "months", "left"]], ["forest"], n_jobs=1
    ).report()
    assert "does not beat giving every row the same curve" in text
    assert "Don't use it" in text


def test_dates_give_the_same_rows_as_durations():
    data = _customers(500)
    data["months"] = np.ceil(data["months"] * 30)
    start = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        np.arange(500) % 5, unit="D"
    )
    ends = start + pd.to_timedelta(data["months"], unit="D")
    dates = data[["calls", "plan"]].assign(
        begun=start.astype(str),
        ended=ends.where(data["left"] == "yes"),
        known=ends,
    )
    by_dates = survival.SurvivalPredictor(
        start="begun", end="ended", as_of="known", group="pair"
    ).fit(dates.assign(pair=np.arange(500)), ["cox"], n_jobs=1)
    plain = survival.SurvivalPredictor("months", "left", group="pair").fit(
        data.drop(columns="noise").assign(pair=np.arange(500)), ["cox"]
    )
    np.testing.assert_allclose(
        by_dates.predict_chances(NEW, [100, 400]),
        plain.predict_chances(NEW, [100, 400]),
        atol=1e-6,
    )


def test_late_entries_correct_a_file_that_only_lists_survivors():
    rng = np.random.default_rng(0)
    count = 6000
    begun = rng.uniform(0, 30, count)
    lasts = 20 * rng.weibull(1.0, count)
    kept = lasts > begun
    data = pd.DataFrame(
        {
            "input": rng.normal(size=count),
            "since": begun,
            "lasted": np.minimum(lasts, begun + 15),
            "over": lasts <= begun + 15,
        }
    )[kept]
    truth = 1 - np.exp(-np.array([10.0, 20.0]) / 20)
    new = pd.DataFrame({"input": [0.0]})
    late = survival.SurvivalPredictor("lasted", "over", entry="since")
    found = late.fit(data, ["cox"], n_jobs=1).predict_chances(new, [10, 20])
    np.testing.assert_allclose(found.iloc[0], truth, atol=0.05)
    naive = survival.SurvivalPredictor(
        "lasted", "over", roles={"since": "ignored"}
    )
    found = naive.fit(data, ["cox"], n_jobs=1).predict_chances(new, [10, 20])
    assert (truth - found.iloc[0] > 0.1).all()


def test_columns_filled_in_afterwards_raise_a_warning():
    data = _customers(400)
    gone = data["left"] == "yes"
    data["reason"] = np.where(gone, "price", None)
    data["paid"] = data["months"] * 20
    # Few customers answered, so this column says little about most rows.
    asked = gone & (np.random.default_rng(1).uniform(size=400) < 0.2)
    data["survey"] = np.where(asked, "fine", None)
    predictor = survival.SurvivalPredictor("months", "left")
    with pytest.warns(_input_leaks.LeakageWarning) as caught:
        predictor.fit(data, ["cox"], n_jobs=1)
    text = str(caught[0].message)
    assert "'reason'" in text and "'paid'" in text and "'calls'" not in text
    assert "'survey' is filled in only once it has happened." in text


@pytest.mark.parametrize(
    ("column", "message"),
    [
        ("code", "- 'code' says far more than any other column on whether it"),
        ("letters", "% of the rows where it has happened and for hardly any "),
        ("refund", "- 'refund' sounds like something that is only recorded "),
        ("reason", "- 'reason' is filled in only once it has happened."),
    ],
)
def test_the_report_questions_columns_that_say_a_lot(column, message, tmp_path):
    """None of these is certain, and a user should look at each of them."""
    data = _customers(600)
    gone = data["left"].eq("yes").to_numpy()
    rng = np.random.default_rng(3)
    data[column] = {
        # A copy of the answer, wrong in one of twenty rows.
        "code": np.where(gone ^ (rng.uniform(size=600) < 0.05), "K2", "K7"),
        "letters": np.where(gone, rng.integers(0, 4, 600), 0),
        "refund": rng.poisson(np.where(gone, 9, 5)),
        "reason": np.where(gone, "price", None),
    }[column]
    path = tmp_path / "customers.csv"
    data.to_csv(path, index=False)
    parser = argparse.ArgumentParser()
    time_to_event.add_arguments(parser)
    words = f"{path} --duration months --event left --models cox"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        time_to_event.execute(parser.parse_args(words.split()))
    report = (tmp_path / "customers-time-to-event/report.txt").read_text(
        "utf-8"
    )
    assert message in report
    assert "'calls'" not in report and "'plan'" not in report


def test_a_users_models_and_classifiers_take_part():
    class Fixed:
        """Always gives the curve of the first customers."""

        def fit(self, inputs, durations, events):
            assert events.dtype == bool and len(inputs) == len(durations)

        def predict_survival(self, inputs, times):
            return np.tile(np.exp(-times / 20), (len(inputs), 1))

    logistic = pipeline.make_pipeline(
        preprocessing.OneHotEncoder(handle_unknown="ignore"),
        linear_model.LogisticRegression(),
    )
    data = (
        _customers(400)
        .drop(columns="noise")
        .assign(months=lambda table: np.ceil(table["months"] / 6) * 6)
    )
    predictor = survival.SurvivalPredictor("months", "left")
    predictor.fit(data, {"fixed": Fixed(), "logistic": logistic}, n_jobs=1)
    board = predictor.leaderboard().set_index("model")["brier"]
    assert board["logistic"] < board["kaplan_meier"]
    assert np.isfinite(board["fixed"])


def test_every_default_model_beats_the_same_curve():
    predictor = survival.SurvivalPredictor("months", "left")
    predictor.fit(_customers(800), folds=3, n_jobs=2)
    board = predictor.leaderboard().set_index("model")["brier"]
    listed = survival.models().query("default and installed")["name"]
    assert set(listed) == set(board.index) - {"ensemble"}
    assert board.idxmax() == "kaplan_meier"


def test_saved_predictors_give_the_same_chances(fitted, tmp_path):
    path = tmp_path / "customers.falak"
    fitted.save(path)
    opened = survival.SurvivalPredictor.load(path, trusted=True)
    pd.testing.assert_frame_equal(
        opened.predict_chances(NEW), fitted.predict_chances(NEW)
    )
    with pytest.raises(ValueError, match="CausePredictor"):
        survival.CausePredictor.load(path, trusted=True)


def test_missing_values_and_new_categories_are_fine(fitted):
    rows = pd.DataFrame(
        {"calls": [None, 1], "plan": ["weekly", None], "noise": [None, 0]}
    )
    assert np.isfinite(fitted.predict_chances(rows, [12])).all(axis=None)
    assert len(fitted.predict_chances(rows.iloc[:1], [12])) == 1


@pytest.mark.parametrize(
    "change, message",
    [
        ({"left": "maybe"}, "Say which of them mean that it happened"),
        ({"left": "no"}, "It happened in 0 rows"),
        ({"months": -1}, "with a time below zero in 'months'"),
        ({"months": "soon"}, "with no number in 'months'"),
    ],
)
def test_wrong_input_says_what_to_do(change, message):
    predictor = survival.SurvivalPredictor("months", "left")
    with pytest.raises(ValueError, match=message):
        predictor.fit(_customers(100).assign(**change), ["cox"], n_jobs=1)


def test_wrong_requests_are_refused(fitted):
    with pytest.raises(ValueError, match="Name either a duration or a start"):
        survival.SurvivalPredictor()
    with pytest.raises(ValueError, match="Unknown model 'magic'"):
        fitted.fit(_customers(100), ["magic"])
    with pytest.raises(ValueError, match="nothing is known about 99 months"):
        fitted.predict_chances(NEW, [99])
    with pytest.raises(ValueError, match="Missing columns: .'calls'"):
        fitted.predict_chances(NEW.drop(columns="calls"))
    with pytest.raises(ValueError, match="Call fit first"):
        survival.SurvivalPredictor("months", "left").report()


def test_causes_share_the_chance_that_anything_happens():
    rng = np.random.default_rng(0)
    count = 6000
    first, second = rng.exponential(20, count), rng.exponential(40, count)
    seen = rng.uniform(5, 60, count)
    ends = np.minimum(np.minimum(first, second), seen)
    cause = np.where(first == ends, "failed", "sold").astype(object)
    cause[seen == ends] = None
    data = pd.DataFrame(
        {"input": rng.normal(size=count), "age": ends, "end": cause}
    )
    predictor = survival.CausePredictor("age", "end").fit(
        data, ["cox"], n_jobs=1
    )
    found = predictor.predict_chances(data.head(3), [10, 30])
    rate = 1 / 20 + 1 / 40
    for time in (10, 30):
        total = 1 - np.exp(-rate * time)
        np.testing.assert_allclose(found[time].sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(
            found[time, "failed"], total * 2 / 3, atol=0.05
        )
        np.testing.assert_allclose(found[time, "sold"], total / 3, atol=0.05)
        assert (found[time, cause_predictor.NOT_YET] > 0).all()


def test_command_writes_the_report_and_the_tables(tmp_path, capsys):
    path, new = tmp_path / "customers.csv", tmp_path / "new.csv"
    data = _customers(300)
    data.to_csv(path, index=False)
    NEW.to_csv(new, index=False)
    parser = argparse.ArgumentParser()
    time_to_event.add_arguments(parser)
    words = f"{path} --duration months --event left --times 6,12 --new {new}"
    args = parser.parse_args([*words.split(), "--models", "cox"])
    time_to_event.execute(args)
    folder = tmp_path / "customers-time-to-event"
    assert (folder / "report.txt").read_text("utf-8") in capsys.readouterr().out
    running = pd.read_csv(folder / "still_running.csv")
    assert len(running) == (data["left"] == "no").sum()
    chances = pd.read_csv(folder / "new_rows.csv")
    opened = survival.SurvivalPredictor.load(
        folder / "model.falak", trusted=True
    )
    np.testing.assert_allclose(
        chances[["chance by 6.0", "chance by 12.0"]],
        opened.predict_chances(NEW, [6, 12]),
    )
    with pytest.raises(ValueError, match="already exists"):
        time_to_event.execute(args)


def test_a_file_without_early_ends_raises_a_warning():
    rng = np.random.default_rng(0)
    begun = pd.Timestamp("2020-01-01") + pd.to_timedelta(
        rng.integers(0, 1500, 3000), unit="D"
    )
    ended = begun + pd.to_timedelta(rng.exponential(700, 3000), unit="D")
    today, opened = pd.Timestamp("2025-01-01"), pd.Timestamp("2023-01-01")
    data = pd.DataFrame(
        {"input": rng.normal(size=3000), "begun": begun, "ended": ended}
    )
    data = data[data["ended"] > opened]
    data["ended"] = data["ended"].where(data["ended"] <= today)
    options = {"start": "begun", "end": "ended", "as_of": today}
    with pytest.warns(UserWarning, match="Nothing happened before 2023-01-0"):
        survival.SurvivalPredictor(**options).fit(data, ["cox"], n_jobs=1)
    data["watched"] = data["begun"].clip(lower=opened)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        survival.SurvivalPredictor(**options, entry="watched").fit(
            data, ["cox"], n_jobs=1
        )
