# SPDX-License-Identifier: SUL-1.0
"""Tests for questions about changed inputs."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.what_if import Change, what_if

DAYS, AHEAD = 200, 7
PRICE, PROMO = -10.0, 30.0


def _panel(seed: int = 0) -> pd.DataFrame:
    """Sells less at a higher price and more in a promotion."""
    rng = np.random.default_rng(seed)
    parts = []
    size = DAYS + AHEAD
    for place, name in enumerate(["north", "south", "007"]):
        price = rng.choice([8.0, 9.0, 10.0, 11.0], size)
        price[-AHEAD:] = 10.0
        promo = (rng.random(size) < 0.2).astype(float)
        promo[-AHEAD:] = 0.0
        week = 8 * np.sin(2 * np.pi * np.arange(size) / 7)
        sales = 200 + 40 * place + PRICE * price + PROMO * promo + week
        dates = pd.date_range("2025-01-01", periods=size)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": sales + rng.normal(0, 1, size),
                    "price": price,
                    "promo": promo,
                    "known_at": dates - pd.Timedelta(60, "D"),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    late = data.groupby("unique_id").cumcount(ascending=False) < AHEAD
    return data[~late], data[late].drop(columns="y")


def _ridge():
    return forecast.regression(lags=(1, 7), windows=())


@pytest.fixture(name="panel", scope="module")
def fixture_panel():
    return _split(_panel())


@pytest.fixture(name="fitted", scope="module")
def fixture_fitted(panel):
    models = {"ridge": _ridge(), "naive": forecast.model("naive")}
    return forecast.Predictor(AHEAD, known=["price", "promo"]).fit(
        panel[0], models, windows=2, calibration_windows=6
    )


def test_finds_the_planted_price_effect(fitted, panel):
    answer = what_if(fitted, panel[1], Change("price", add=1))
    total = answer.totals.iloc[0]
    assert total["difference"] == pytest.approx(PRICE * 3 * AHEAD, rel=0.1)
    assert total["percent"] == pytest.approx(
        total["difference"] / total["plan"], rel=1e-12
    )
    assert "falls by" in answer.report()
    assert "no proof of cause" in str(answer)


def test_equals_a_forecast_of_the_edited_plan(fitted, panel):
    future = panel[1]
    edited = future.copy()
    chosen = (future["unique_id"] == "south") & (future["ds"] >= "2025-07-22")
    edited.loc[chosen, "promo"] = 1.0
    edited["price"] *= 0.9
    # Rows in any order, dates as text and numbers as text are fine.
    messy = future.sample(frac=1, random_state=3).astype(
        {"ds": str, "price": str}
    )
    answer = what_if(
        fitted,
        messy,
        [
            Change("promo", set=1, start="2025-07-22", series="south"),
            Change("price", multiply=0.9),
        ],
        level=0.7,
    ).table
    plain = fitted.predict(future)
    ranges = fitted.predict_intervals(edited, level=0.7)
    assert answer["unique_id"].tolist() == plain["unique_id"].tolist()
    np.testing.assert_allclose(answer["plan"], plain["prediction"])
    np.testing.assert_allclose(answer["forecast"], ranges["prediction"])
    np.testing.assert_allclose(answer["low"], ranges["lower"])
    np.testing.assert_allclose(answer["high"], ranges["upper"])
    np.testing.assert_array_equal(
        answer["difference"], answer["forecast"] - answer["plan"]
    )


def test_changes_only_the_chosen_series_and_dates(fitted, panel):
    change = Change("promo", set=1, start="2025-07-22", series=["007"])
    table = what_if(fitted, panel[1], change).table
    touched = table["difference"] != 0
    assert set(table.loc[touched, "unique_id"]) == {"007"}
    assert table.loc[touched, "ds"].min() == pd.Timestamp("2025-07-22")
    first = table[touched].iloc[0]
    assert first["difference"] == pytest.approx(PROMO, rel=0.1)


def test_named_scenarios_are_apart_and_lists_go_together(fitted, panel):
    promo, price = Change("promo", set=1), Change("price", add=-1)
    answer = what_if(
        fitted,
        panel[1],
        {"promo": promo, "price": price, "both": [promo, price]},
    )
    moves = answer.totals.set_index("scenario")["difference"]
    assert moves["both"] == pytest.approx(moves["promo"] + moves["price"])
    assert list(moves.index) == ["promo", "price", "both"]
    assert answer.report().count("What if ") == 3


def test_edits_apply_in_order(fitted, panel):
    edits = [{"column": "price", "add": 1}, {"column": "price", "multiply": 2}]
    doubled = what_if(fitted, panel[1], edits).table["forecast"]
    direct = what_if(fitted, panel[1], Change("price", set=22)).table
    np.testing.assert_allclose(doubled, direct["forecast"])


def test_says_when_the_models_ignore_the_input(panel):
    models = {"theta": forecast.model("theta"), "naive": _naive()}
    blind = forecast.Predictor(AHEAD, known=["price", "promo"]).fit(
        panel[0], models, windows=1
    )
    answer = what_if(blind, panel[1], Change("price", set=9))
    assert not answer.table["difference"].any()
    text = answer.report()
    assert "stays at" in text
    assert "no model in use looks at price" in text
    assert "no difference between" not in text


def _naive():
    return forecast.model("naive")


def test_says_which_part_of_the_mix_ignores_the_input(panel):
    models = {"ridge": _ridge(), "naive": _naive()}
    mixed = forecast.Predictor(AHEAD, known=["price", "promo"]).fit(
        panel[0], models, windows=1, weights={"ridge": 0.6, "naive": 0.4}
    )
    answer = what_if(mixed, panel[1], Change("price", add=1))
    warnings = [text for _, text in answer.warnings]
    assert any("40% of the weight" in text for text in warnings)
    # Only the model that reacts counts for the spread between models.
    table = answer.table
    np.testing.assert_allclose(table["lowest"], table["highest"])
    np.testing.assert_allclose(table["difference"], 0.6 * table["lowest"])


def test_tells_a_learned_zero_from_a_blind_model(panel):
    rows = panel[0].assign(promo=0.0)
    future = panel[1]
    fitted = forecast.Predictor(AHEAD, known=["price", "promo"]).fit(
        rows, {"ridge": _ridge()}, windows=1
    )
    answer = what_if(fitted, future, Change("promo", set=1))
    text = answer.report()
    assert "never this far out before" in text
    assert "so far always 0" in text


def test_counts_past_dates_like_a_loop(fitted, panel):
    history, future = panel
    history = history.copy()
    answer = what_if(fitted, future, Change("price", set=8.5)).table
    for name, rows in answer.groupby("unique_id"):
        past = history.loc[history["unique_id"] == name, "price"]
        assert (rows["past_rows"] == (past <= 8.5).sum()).all()
    assert not what_if(fitted, future, Change("price", set=9)).warnings


def test_warns_about_values_never_seen(fitted, panel):
    answer = what_if(fitted, panel[1], Change("price", set=20))
    assert (answer.table["past_rows"] == 0).all()
    [(name, text)] = answer.warnings
    assert name == "price at 20"
    assert "never this far out before" in text
    assert "between 8 and 11" in text


def test_warns_about_rare_values_and_those_of_other_series(panel):
    history, future = panel
    history = history.copy()
    rows = history.index[history["unique_id"] == "north"][[5, 50]]
    history.loc[rows, "price"] = 15.0
    fitted = forecast.Predictor(AHEAD, known=["price", "promo"]).fit(
        history, {"ridge": _ridge()}, windows=1
    )
    answer = what_if(fitted, future, Change("price", set=15))
    warnings = [text for _, text in answer.warnings]
    assert any("only in other series (007" in text for text in warnings)
    assert any("fewer than 5 past dates (north" in text for text in warnings)
    assert not any("No model can know" in text for text in warnings)


def test_warns_when_two_inputs_always_moved_together(panel):
    history, future = panel
    history = history.assign(promo=(history["price"] == 8).astype(float))
    cheap = history.assign(price=np.where(history["promo"] == 1, 8.0, 10.0))
    fitted = forecast.Predictor(AHEAD, known=["price", "promo"]).fit(
        cheap, {"ridge": _ridge()}, windows=1
    )
    text = what_if(fitted, future, Change("price", set=8)).report()
    assert "price and promo moved together" in text


def test_warns_when_an_input_follows_the_calendar(panel):
    history, future = panel
    sunday = history["ds"].dt.day_of_week == 6
    fitted = forecast.Predictor(AHEAD, known=["promo"]).fit(
        history.assign(promo=sunday.astype(float)).drop(columns="price"),
        {"ridge": _ridge()},
        windows=1,
    )
    text = what_if(fitted, future, Change("promo", set=1)).report()
    assert "same days of every season" in text


def test_works_with_whole_numbers_as_dates(panel):
    history, future = (
        rows.assign(
            ds=(rows["ds"] - pd.Timestamp("2025-01-01")).dt.days,
            known_at=-1,
        )
        for rows in panel
    )
    fitted = forecast.Predictor(AHEAD, freq=1, known=["price", "promo"]).fit(
        history, {"ridge": _ridge()}, windows=1
    )
    change = Change("price", add=1, start=203)
    table = what_if(fitted, future, change).table
    assert table["ds"].dtype.kind == "i"
    assert table.loc[table["difference"] != 0, "ds"].min() == 203


def test_a_saved_predictor_gives_the_same_answer(fitted, panel, tmp_path):
    fitted.save(tmp_path / "model.falak")
    again = forecast.Predictor.load(tmp_path / "model.falak")
    change = Change("price", add=1)
    pd.testing.assert_frame_equal(
        what_if(fitted, panel[1], change).table,
        what_if(again, panel[1], change).table,
    )


def test_leaves_the_plan_alone(fitted, panel):
    before = panel[1].copy()
    what_if(fitted, panel[1], Change("price", add=1))
    pd.testing.assert_frame_equal(before, panel[1])


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "exactly one of set, add or multiply"),
        ({"set": 1, "add": 1}, "exactly one of set, add or multiply"),
        ({"set": float("nan")}, "set must be a number"),
        ({"add": "2"}, "add must be a number"),
    ],
)
def test_rejects_unclear_changes(options, message):
    with pytest.raises(ValueError, match=message):
        Change("price", **options)


@pytest.mark.parametrize(
    "changes, message",
    [
        (Change("weather", set=1), "'weather' cannot be changed"),
        (Change("price", set=10), "changes nothing"),
        (Change("price", set=9, start="2030-01-01"), "matches no planned date"),
        (Change("price", set=9, series="west"), "No plan for series"),
        ({"column": "price", "times": 2}, "A change has the fields"),
        ({}, "at least one change"),
        ({"empty": []}, "lists no change"),
        ("price", "Expected a forecast.Change"),
    ],
)
def test_says_what_is_wrong_with_a_question(fitted, panel, changes, message):
    with pytest.raises(ValueError, match=message):
        what_if(fitted, panel[1], changes)


def test_needs_an_input_that_is_known_ahead(panel):
    rows = panel[0][["unique_id", "ds", "y"]]
    fitted = forecast.Predictor(AHEAD).fit(rows, {"naive": _naive()})
    with pytest.raises(ValueError, match="no inputs to change"):
        what_if(fitted, panel[1], Change("price", add=1))
