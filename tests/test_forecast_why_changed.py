# SPDX-License-Identifier: SUL-1.0
"""Tests for the reasons of a changed forecast."""

import itertools

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _change_worlds as worlds
from falak_ml.forecast.why_changed import explain_change

AHEAD = 7
FIRST, SECOND = pd.Timestamp("2025-06-02"), pd.Timestamp("2025-06-05")
REASONS = ["new data", "corrections", "inputs", "models"]


def _panel() -> pd.DataFrame:
    """Sells more in a promotion, in two series."""
    rng = np.random.default_rng(3)
    dates = pd.date_range("2025-01-01", "2025-06-20")
    parts = []
    for name, level in (("north", 100.0), ("south", 200.0)):
        promo = (rng.random(len(dates)) < 0.3).astype(float)
        noise = rng.normal(0, 1, len(dates))
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": level + 20 * promo + noise,
                    "promo": promo,
                    "known_at": dates - pd.Timedelta(days=60),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _plan(data: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    end = origin + pd.Timedelta(days=AHEAD)
    return data[data["ds"].ge(origin) & data["ds"].lt(end)].drop(columns="y")


def _models(lags=(1, 7)):
    return {"ridge": forecast.regression(lags=lags, windows=())}


def _fit(data: pd.DataFrame, origin: pd.Timestamp, models=None):
    predictor = forecast.Predictor(AHEAD, known=["promo"], metric="mae")
    rows = data[data["ds"] < origin]
    return predictor.fit(rows, models or _models(), windows=2)


@pytest.fixture(name="data", scope="module")
def fixture_data():
    return _panel()


@pytest.fixture(name="old", scope="module")
def fixture_old(data):
    return _fit(data, FIRST)


def _explain(old, new, data, plan=None):
    plan = _plan(data, SECOND) if plan is None else plan
    return explain_change(
        old, new, old_future=_plan(data, FIRST), new_future=plan
    )


def test_new_rows_alone_get_the_whole_change(data, old):
    found = _explain(old, _fit(data, SECOND), data)
    table = found.table
    assert table["ds"].min() == SECOND
    assert table["ds"].max() == FIRST + pd.Timedelta(days=AHEAD - 1)
    assert set(table["unique_id"]) == {"north", "south"}
    np.testing.assert_allclose(table["new data"], table["change"], atol=1e-9)
    assert not table[["corrections", "inputs", "models"]].to_numpy().any()


def test_both_forecasts_are_the_ones_predict_returns(data, old):
    new = _fit(data, SECOND)
    table = _explain(old, new, data).table.set_index(["unique_id", "ds"])
    for name, side, origin in (("old", old, FIRST), ("new", new, SECOND)):
        rows = side.predict(_plan(data, origin))
        rows = rows.set_index(["unique_id", "ds"])["prediction"]
        np.testing.assert_allclose(table[name], rows.loc[table.index])


def test_edited_plan_moves_only_its_own_series_and_date(data, old):
    plan = _plan(data, FIRST)
    # Pick a planned date without a promotion and add one.
    spot = plan[(plan["unique_id"] == "south") & (plan["promo"] == 0)].iloc[0]
    row = plan["unique_id"].eq("south") & plan["ds"].eq(spot["ds"])
    edited = plan.assign(promo=plan["promo"].where(~row, 1.0))
    found = _explain(old, _fit(data, FIRST), data, edited)
    table = found.table.set_index(["unique_id", "ds"])
    moved = table["inputs"][table["inputs"] != 0]
    assert ("south", spot["ds"]) in moved.index
    assert set(moved.index.get_level_values(0)) == {"south"}
    assert moved["south", spot["ds"]] == pytest.approx(20, abs=1)
    np.testing.assert_allclose(table["inputs"], table["change"], atol=1e-9)
    assert "promo edited on 1 date" in found.reasons["what"].iloc[0]


def test_correction_of_the_past_is_told_from_new_rows(data, old):
    fixed = data.copy()
    late = fixed["ds"].between("2025-05-26", "2025-06-01")
    fixed.loc[late & (fixed["unique_id"] == "north"), "y"] += 50
    found = _explain(old, _fit(fixed, FIRST), data, _plan(data, FIRST))
    table = found.table
    np.testing.assert_allclose(table["corrections"], table["change"], atol=1e-9)
    north = found.reasons.query("unique_id == 'north'").iloc[0]
    assert north["reason"] == "corrections"
    assert north["change"] > 0
    assert "7 past rows corrected, by +350 in total" in north["what"]
    south = found.reasons.query("unique_id == 'south'")
    assert set(south["what"]) <= {"past data of other series changed"}


def test_other_models_get_the_change_on_the_same_data(data, old):
    new = _fit(data, FIRST, {"naive": forecast.model("naive")})
    found = _explain(old, new, data, _plan(data, FIRST))
    table = found.table
    np.testing.assert_allclose(table["models"], table["change"], atol=1e-9)
    text = found.reasons["what"].iloc[0]
    assert text == "the mix is now naive 100% instead of ridge 100%"


def test_identical_forecasts_have_no_reason(data, old):
    found = _explain(old, _fit(data, FIRST), data, _plan(data, FIRST))
    assert not found.table["change"].any()
    assert found.reasons.empty
    assert "unchanged at" in found.report()


def _everything(data):
    """Changes all four ingredients at once."""
    late = data["ds"].between("2025-05-20", "2025-06-01")
    fixed = data.assign(y=data["y"] + 30 * late)
    plan = _plan(data, SECOND)
    plan = plan.assign(promo=1 - plan["promo"])
    return _fit(fixed, SECOND, _models((1, 2, 7))), plan


def test_parts_add_up_to_the_change(data, old):
    new, plan = _everything(data)
    found = _explain(old, new, data, plan)
    table = found.table
    assert (table[REASONS].abs().sum() > 0).all()
    np.testing.assert_allclose(
        table[REASONS].sum(axis=1), table["change"], atol=1e-9
    )
    np.testing.assert_allclose(table["new"] - table["old"], table["change"])
    sums = found.reasons.groupby("unique_id")["change"].sum()
    totals = table.groupby("unique_id")["change"].sum()
    np.testing.assert_allclose(sums, totals.loc[sums.index])
    for _, rows in found.reasons.groupby("unique_id"):
        assert rows["change"].abs().is_monotonic_decreasing


@pytest.mark.parametrize("reason", ["corrections", "models"])
def test_mixtures_equal_training_on_the_mixed_rows(data, old, reason):
    """Trains both halfway points by hand and averages the two orders."""
    fixed, models = data.copy(), None
    if reason == "corrections":
        late = fixed["ds"].between("2025-05-26", "2025-06-01")
        fixed.loc[late & (fixed["unique_id"] == "north"), "y"] += 50
    else:
        models = _models((1, 2))
    new = _fit(fixed, SECOND, models)
    table = _explain(old, new, data).table.set_index(["unique_id", "ds"])

    def predicted(predictor, origin):
        rows = predictor.predict(_plan(data, origin))
        rows = rows.set_index(["unique_id", "ds"])["prediction"]
        return rows.loc[table.index]

    news_only = predicted(_fit(data, SECOND), SECOND)
    other_only = predicted(_fit(fixed, FIRST, models), FIRST)
    news = (news_only - table["old"] + table["new"] - other_only) / 2
    other = (other_only - table["old"] + table["new"] - news_only) / 2
    np.testing.assert_allclose(table["new data"], news, atol=1e-6)
    np.testing.assert_allclose(table[reason], other, atol=1e-6)
    assert news.abs().max() > 0.01 and other.abs().max() > 0.01


def test_shares_are_the_average_over_every_order(monkeypatch):
    """Compares the split with a table of made-up mixtures."""
    rng = np.random.default_rng(0)
    values = {}

    def made_up(_, changed):
        return values.setdefault(changed, rng.normal(size=1))

    monkeypatch.setattr(worlds.Worlds, "active", tuple(REASONS))
    monkeypatch.setattr(worlds.Worlds, "grid", pd.RangeIndex(1))
    monkeypatch.setattr(worlds.Worlds, "forecast", made_up)
    pair = worlds.Worlds(None, None)
    split = pair.split().iloc[0]
    for name in REASONS:
        others = [other for other in REASONS if other != name]
        expected = 0.0
        for size in range(4):
            weight = 1 / (4 * [1, 3, 3, 1][size])
            for group in itertools.combinations(others, size):
                group = frozenset(group)
                gain = values[group | {name}] - values[group]
                expected += weight * gain[0]
        assert split[name] == pytest.approx(expected)


def test_saved_files_give_the_same_answer(data, old, tmp_path):
    new = _fit(data, SECOND)
    old.save(tmp_path / "old")
    new.save(tmp_path / "new")
    direct = _explain(old, new, data)
    opened = _explain(tmp_path / "old", str(tmp_path / "new"), data)
    pd.testing.assert_frame_equal(opened.table, direct.table)
    assert opened.report() == direct.report()


def test_wrong_input_says_what_to_do(data, old):
    new = _fit(data, SECOND)
    with pytest.raises(ValueError, match="Pass old_future"):
        explain_change(old, new, new_future=_plan(data, SECOND))
    with pytest.raises(ValueError, match="Pass the older one first"):
        explain_change(
            new,
            old,
            old_future=_plan(data, SECOND),
            new_future=_plan(data, FIRST),
        )
    with pytest.raises(ValueError, match="Expected a fitted Predictor"):
        explain_change({}, new)
    far = pd.Timestamp("2025-06-12")
    with pytest.raises(ValueError, match="share no series and date"):
        _explain(old, _fit(data, far), data, _plan(data, far))


def test_series_on_one_side_are_named(data, old):
    north = data[data["unique_id"] == "north"]
    new = _fit(north, SECOND)
    found = _explain(old, new, data, _plan(north, SECOND))
    assert set(found.table["unique_id"]) == {"north"}
    assert "only in the older forecast" in found.report()
    assert "south" in found.notes[0]
