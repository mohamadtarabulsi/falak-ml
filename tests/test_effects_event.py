# SPDX-License-Identifier: SUL-1.0
"""Checks events, tests by region and marketing spend on planted data."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import effects
from falak_ml.effects import _counterfactuals
from falak_ml.effects import _event_runs
from falak_ml.effects import _panels
from falak_ml.effects import _rehearsal

_START = pd.Timestamp("2024-04-10")


def _panel(lift: float = 0.0, places: int = 12, seed: int = 0) -> pd.DataFrame:
    """Provides places that share two hidden movements over 120 days."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=_START + pd.Timedelta(19, "D"), periods=120)
    common = rng.normal(size=(120, 2)).cumsum(axis=0)
    values = 100 + common @ rng.uniform(size=(2, places))
    values = values + rng.normal(size=(120, places))
    values[100:, 0] += lift
    return pd.DataFrame(
        {
            "unique_id": np.repeat([f"p{i}" for i in range(places)], 120),
            "ds": np.tile(dates, places),
            "y": values.T.ravel(),
        }
    )


def test_event_finds_the_planted_lift() -> None:
    """The range holds the truth and nothing is found where nothing was."""
    found = effects.event_effect(_panel(6.0), "p0", _START)
    low, high = found.effect_range()
    assert low < 6 < high
    assert high - low < 6
    assert found.total == pytest.approx(20 * found.effect)
    table = found.table()
    assert len(table) == 20
    assert table["gap"].mean() == pytest.approx(found.effect)
    assert found.weights()["weight"].sum() == pytest.approx(1)
    calm = effects.event_effect(_panel(), "p0", _START)
    low, high = calm.effect_range()
    assert low < 0 < high


def test_event_without_other_places() -> None:
    """One series alone is continued from its own past."""
    rng = np.random.default_rng(0)
    dates = pd.date_range(end=_START + pd.Timedelta(13, "D"), periods=126)
    values = 100 + 10 * (dates.day_of_week == 5) + rng.normal(size=126)
    values = np.asarray(values) + 5.0 * (dates >= _START)
    data = pd.DataFrame({"unique_id": "shop", "ds": dates, "y": values})
    found = effects.event_effect(data, "shop", _START)
    low, high = found.effect_range()
    assert 0 < low < 5 < high
    assert set(found.leaderboard()["model"]) <= set(_counterfactuals.ALONE)


def test_event_ignores_the_order_of_rows() -> None:
    """Shuffled rows and dates as text give the same answer."""
    data = _panel(6.0)
    mixed = data.sample(frac=1, random_state=0)
    mixed["ds"] = mixed["ds"].dt.strftime("%Y-%m-%d")
    models = ["synthetic_did"]
    first = effects.event_effect(data, "p0", _START, models=models)
    second = effects.event_effect(mixed, "p0", "2024-04-10", models=models)
    assert second.effect == pytest.approx(first.effect)
    assert second.report() == first.report()


def test_same_change_equals_difference_in_differences() -> None:
    """The simplest comparison is a formula of four averages."""
    data = _panel(6.0)
    data["after"] = data["ds"] >= _START
    data["event"] = data["unique_id"] == "p0"
    means = data.groupby(["event", "after"])["y"].mean()
    formula = (means[True, True] - means[True, False]) - (
        means[False, True] - means[False, False]
    )
    found = effects.event_effect(
        data, "p0", _START, models=["same_change"], relative=False
    )
    board = found.leaderboard().set_index("model")
    assert board.loc["same_change", "effect"] == pytest.approx(formula)


def test_synthetic_control_recovers_an_exact_mix() -> None:
    """A place that is a mix of others gets exactly those shares."""
    rng = np.random.default_rng(3)
    others = 50 + rng.normal(size=(60, 5)).cumsum(axis=0)
    truth = np.array([0.6, 0.4, 0, 0, 0])
    target = others @ truth
    target[40:] += 7
    dates = pd.date_range("2024-01-01", periods=60)
    case = _counterfactuals.Case(target, others, 40, 1, dates, 7)
    line = _counterfactuals.synthetic_control(case)
    assert line.weights == pytest.approx(truth, abs=1e-3)
    gap = (target - line.expected)[40:]
    assert gap == pytest.approx(np.full(20, 7.0), abs=0.05)


def test_range_uses_the_misses_of_pretend_events() -> None:
    """With many pretend events the range covers the requested share."""
    ratios = np.arange(1.0, 100.0)
    assert _event_runs.margin(ratios, 0.9) == 90
    assert _event_runs.margin(-ratios, 0.9) == 90
    assert _event_runs.margin(np.ones(3), 0.9) > 1.5


def test_event_messages() -> None:
    """Wrong input stops with the next step."""
    data = _panel()
    with pytest.raises(ValueError, match="No series is named 'mars'"):
        effects.event_effect(data, "mars", _START)
    with pytest.raises(ValueError, match="Pass start"):
        effects.event_effect(data, "p0")
    with pytest.raises(ValueError, match="no dates after"):
        effects.event_effect(data, "p0", "2030-01-01")
    with pytest.raises(ValueError, match="dates before the event"):
        effects.event_effect(data, "p0", data["ds"].min())
    with pytest.raises(ValueError, match="several rows for one date"):
        effects.event_effect(pd.concat([data, data]), "p0", _START)


def test_other_column_names_give_the_same_answer() -> None:
    """A table whose value alone has its usual name needs no renaming."""
    plain = _panel(6.0)
    named = plain.rename(columns={"unique_id": "city", "ds": "day"})
    named = named.assign(rain=np.arange(len(named)) % 7)
    wanted = effects.event_effect(plain, "p0", _START)
    found = effects.event_effect(named, "p0", _START)
    assert found.effect == pytest.approx(wanted.effect)
    assert "Read 'city' as the place, 'day' as the date" in found.report()
    plan = effects.plan_region_test(named[named["day"] < _START], 14)
    assert "and 'y' as the value" in plan.report()
    with pytest.raises(ValueError, match="names the places"):
        effects.plan_region_test(named.query("city == 'p0'")[["day", "y"]], 7)


def test_a_sudden_jump_is_not_repaired_as_a_typo() -> None:
    """One day at ten times the usual sales is the effect to measure."""
    panel = _panel()
    spike = (panel["unique_id"] == "p0") & (panel["ds"] == _START)
    panel.loc[spike, "y"] *= 10
    panel = panel.rename(columns={"y": "Sales"})
    found = effects.event_effect(panel, "p0", _START, end=_START)
    assert found.effect == pytest.approx(900, rel=0.1)


def test_region_plan_keeps_its_promise() -> None:
    """Effects of the promised size are found when the test is run."""
    plan = effects.plan_region_test(_panel(places=8), 10, regions=2)
    assert len(plan.treat) == 2
    assert sorted([*plan.treat, *plan.keep]) == [f"p{i}" for i in range(8)]
    assert 0 < plan.smallest_effect < 0.1
    assert plan.chance is None
    asked = effects.plan_region_test(
        _panel(places=8), 10, 2 * plan.smallest_effect, regions=2
    )
    assert asked.treat == plan.treat
    assert asked.chance > 0.95


def test_region_plan_respects_choices() -> None:
    """Named regions are treated and excluded ones take no part."""
    plan = effects.plan_region_test(
        _panel(places=8), 10, 0.05, regions=2, include=["p3"], exclude=["p5"]
    )
    assert "p3" in plan.treat
    assert "p5" not in [*plan.treat, *plan.keep]
    with pytest.raises(ValueError, match="as a share"):
        effects.plan_region_test(_panel(), 10, 5)


def test_rehearsal_errors_come_from_other_dates() -> None:
    """The dates that choose a region don't say how well it does."""
    table = _panels.read(_panel(places=5), [])
    panel = table.scaled(len(table.dates), False)
    ends = len(table.dates) - np.arange(0, 70, 7)
    rehearsal = _rehearsal.Rehearsal(panel, 14, ends, 7, np.arange(5))
    errors = np.array([rehearsal.errors([place], ends) for place in range(5)])
    half, losses = len(ends) // 2, errors**2
    first = losses[:, :half].mean(axis=1).argmin()
    second = losses[:, half:].mean(axis=1).argmin()
    chosen, found = _rehearsal.best(rehearsal, 1, ())
    assert chosen.tolist() == [losses.mean(axis=1).argmin()]
    expected = np.r_[errors[first, half:], errors[second, :half]]
    np.testing.assert_allclose(found, expected)


def test_rehearsal_equals_an_event_on_the_same_dates() -> None:
    """The plan measures past windows like event_effect would."""
    data = _panel(places=8)
    plan = effects.plan_region_test(data, 10, regions=2)
    dates = np.sort(data["ds"].unique())
    options = dict(models=["synthetic_did"], relative=False)
    found = []
    for back in range(0, 5 * 14, 5):
        window = data[data["ds"] <= dates[-1 - back]]
        event = effects.event_effect(
            window, plan.treat, dates[-10 - back], **options
        )
        found.append(event.effect / event.table()["expected"].mean())
    table = _panels.read(data, [])
    panel = table.scaled(len(dates), False)
    ends = _rehearsal.windows(len(dates), 10, 7)
    rehearsal = _rehearsal.Rehearsal(panel, 10, ends, 7, np.arange(8))
    places = [panel.names.index(name) for name in plan.treat]
    errors = rehearsal.errors(places, ends[: len(found)])
    assert errors == pytest.approx(np.array(found))
