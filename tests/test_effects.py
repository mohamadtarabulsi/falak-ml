# SPDX-License-Identifier: SUL-1.0
"""Checks estimated effects of a treatment against known answers."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import tree

from falak_ml import effects
from falak_ml.effects import _estimates
from falak_ml.effects import _hidden
from falak_ml.effects import _learners
from falak_ml.effects import _nuisances
from falak_ml.tables import _columns

_LINES = {"linear": _learners.straight()}


def _chosen(count: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Gives loyal customers more discounts and more sales. The effect is 3."""
    rng = np.random.default_rng(seed)
    loyal = rng.normal(size=count)
    region = rng.choice(["north", "south"], count)
    treated = rng.uniform(size=count) < 1 / (1 + np.exp(-loyal))
    noise = rng.normal(0, 2, count)
    return pd.DataFrame(
        {
            "loyal": loyal,
            "region": region,
            "discount": np.where(treated, "yes", "no"),
            "sales": 50
            + 8 * loyal
            + 4 * (region == "north")
            + 3 * treated
            + noise,
        }
    )


def _fit(data: pd.DataFrame, models=None, **options):
    model = effects.EffectEstimator("discount", "sales", **options)
    return model.fit(
        data, models, learners=_LINES, repeats=1, pretend=2, n_jobs=1
    )


def _row(model, name: str) -> pd.Series:
    return model.leaderboard().set_index("model").loc[name]


def test_removes_the_difference_between_the_groups() -> None:
    """The plain comparison is far off and the default method is not."""
    data = _chosen()
    before = data.copy()
    model = _fit(data)
    pd.testing.assert_frame_equal(data, before)
    low, high = model.effect_range()
    assert low < 3 < high
    assert high - low < 1
    plain = _row(model, "difference")
    means = data.groupby("discount")["sales"].mean()
    assert plain["effect"] == pytest.approx(means["yes"] - means["no"])
    assert plain["low"] > 7
    runs = model.pretend_runs()
    assert (runs["difference"] > 4).all()
    assert (runs["effect"].abs() < 0.6).all()
    text = model.report()
    assert "discount=yes raised sales by" in text
    assert "every important reason" in text


def test_random_treatment_matches_welch_and_regression() -> None:
    """An A/B test gives the usual two-sample error, and a smaller one."""
    rng = np.random.default_rng(1)
    data = _chosen(600)
    treated = rng.permutation(np.arange(600) % 2)
    data["sales"] = 10 + 5 * data["loyal"] + 2 * treated + rng.normal(size=600)
    data["discount"] = treated
    model = _fit(data, random=True)
    plain, adjusted = _row(model, "difference"), _row(model, "adjusted")
    groups = [data["sales"][treated == kind] for kind in (0, 1)]
    error = np.sqrt(sum(part.var() / len(part) for part in groups))
    assert plain["effect"] == pytest.approx(groups[1].mean() - groups[0].mean())
    width = _estimates.Estimate(0.0, error, 299).bounds(0.9)[1]
    assert (plain["high"] - plain["low"]) / 2 == pytest.approx(width, rel=0.01)
    assert adjusted["used"]
    assert adjusted["low"] < 2 < adjusted["high"]
    assert adjusted["high"] - adjusted["low"] < width


def test_amounts_give_the_change_per_unit() -> None:
    """The effect of an amount is the slope that is left over."""
    rng = np.random.default_rng(2)
    loyal = rng.normal(size=800)
    amount = 10 + 3 * loyal + rng.normal(0, 2, 800)
    sales = 0.7 * amount + 6 * loyal + rng.normal(size=800)
    data = pd.DataFrame({"loyal": loyal, "discount": amount, "sales": sales})
    model = _fit(data)
    low, high = model.effect_range()
    assert low < 0.7 < high
    design = np.column_stack([np.ones(800), amount, loyal])
    slope = np.linalg.lstsq(design, sales, rcond=None)[0][1]
    assert model.effect == pytest.approx(slope, abs=0.02)
    assert _row(model, "adjusted")["effect"] == pytest.approx(slope, abs=0.02)
    assert _row(model, "difference")["low"] > 1.5
    random = _fit(data.assign(discount=rng.permutation(amount)), random=True)
    assert _row(random, "adjusted")["used"]
    low, high = random.effect_range()
    assert low < 0 < high


def test_effect_on_the_treated_differs_from_the_effect_on_all() -> None:
    """Rows that gain more are treated more often here."""
    rng = np.random.default_rng(3)
    need = rng.integers(0, 2, 3000)
    treated = rng.uniform(size=3000) < np.where(need, 0.8, 0.2)
    sales = 5 * need + treated * (1 + 4 * need) + rng.normal(size=3000)
    data = pd.DataFrame({"need": need, "discount": treated, "sales": sales})
    data["discount"] = data["discount"].astype(int)
    assert _fit(data).effect == pytest.approx(3, abs=0.2)
    model = _fit(data, on="treated")
    assert model.effect == pytest.approx(4.2, abs=0.2)
    text = model.report()
    assert "for the rows that got it" in text
    assert f"All {treated.sum():,} treated rows have" in text
    # Untreated, those rows would have reached 5 * 0.8 on average.
    assert model.effect / 4 == pytest.approx(
        float(text.split("That is ")[1].split("%")[0]) / 100, abs=0.06
    )


def test_predictions_never_saw_their_row() -> None:
    """A model that learns noise by heart must not know held-out rows."""
    rng = np.random.default_rng(6)
    frame = pd.DataFrame({"noise": rng.normal(size=400)})
    outcome = rng.normal(size=400)
    treatment = rng.integers(0, 2, 400).astype(float)
    noise = (_columns.Column("noise", "number"),)
    rows = _nuisances.Rows(frame, noise, treatment, outcome, True)
    learner = _learners.Learner(
        tree.DecisionTreeRegressor(), tree.DecisionTreeClassifier()
    )
    guesses = _nuisances.guess(rows, {"tree": learner}, rows.split(5, 0))
    for guess, answer in (
        (guesses.treated, outcome),
        (guesses.untreated, outcome),
        (guesses.chance, treatment),
    ):
        assert abs(np.corrcoef(guess, answer)[0, 1]) < 0.2


def test_groups_widen_the_range() -> None:
    """Copies of the same customers add no information."""
    data = _chosen(300)
    data["customer"] = np.arange(300)
    copies = pd.concat([data] * 4, ignore_index=True)
    rows = _fit(copies.drop(columns="customer"), ["difference"], random=True)
    grouped = _fit(copies, ["difference"], random=True, group="customer")

    def width(model) -> float:
        low, high = model.effect_range()
        return high - low

    assert width(grouped) / width(rows) == pytest.approx(2, rel=0.03)


def test_hidden_cause_strength_solves_its_own_equation() -> None:
    """A cause of the reported strength moves the effect exactly to zero."""
    strength = _hidden.needed(2.0, 5.0)
    assert _hidden.shift(strength, strength, 5.0) == pytest.approx(2.0)
    assert _hidden.needed(0.0, 5.0) == 0
    table = _fit(_chosen()).hidden_causes()
    assert table["input"].iat[0] == "loyal"
    assert table["shift"].is_monotonic_decreasing


def test_own_function_and_saved_file(tmp_path) -> None:
    """A user's function runs beside the baseline and results reopen."""

    def halves(inputs, treatment, outcome):
        assert "loyal" in inputs
        gap = outcome[treatment == 1].mean() - outcome[treatment == 0].mean()
        return gap / 2, 1.0

    model = _fit(_chosen(200), {"halves": halves})
    assert list(model.leaderboard()["model"]) == ["difference", "halves"]
    plain = _row(model, "difference")["effect"]
    # Rows without counterparts are left out, so the halves differ a little.
    assert model.effect == pytest.approx(plain / 2, rel=0.1)
    model = _fit(_chosen(200))
    model.save(tmp_path / "effect.falak")
    opened = effects.EffectEstimator.load(
        tmp_path / "effect.falak", trusted=True
    )
    assert opened.report() == model.report()


def test_effect_by_group_and_missing_rows() -> None:
    """Rows without an outcome are counted, and groups get their own effect."""
    rng = np.random.default_rng(5)
    count = 2000
    region = rng.choice(["north", "south"], count)
    treated = rng.integers(0, 2, count)
    sales = treated * np.where(region == "north", 4.0, 0.0)
    sales = sales + rng.normal(size=count)
    data = pd.DataFrame({"region": region, "discount": treated, "sales": sales})
    data.loc[:9, "sales"] = np.nan
    model = _fit(data, random=True)
    assert "10 rows without a treatment or an outcome" in model.report()
    table = model.by(data, "region").set_index("region")
    assert table.loc["north", "low"] < 4 < table.loc["north", "high"]
    assert table.loc["south", "low"] < 0 < table.loc["south", "high"]
    assert table["rows"].sum() == count - 10


def test_messages_say_what_to_do() -> None:
    """Wrong input stops with the next step in plain words."""
    data = _chosen(100)
    with pytest.raises(ValueError, match="Call fit first"):
        effects.EffectEstimator("discount", "sales").report()
    with pytest.raises(ValueError, match="Missing columns: .'sales'"):
        _fit(data.drop(columns="sales"))
    with pytest.raises(ValueError, match="nothing to compare"):
        _fit(data.assign(discount="yes"))
    with pytest.raises(ValueError, match="treated='blue' or treated='red'"):
        _fit(data.replace({"discount": {"yes": "red", "no": "blue"}}))
    with pytest.raises(ValueError, match="Expected models from"):
        _fit(data, ["magic"])
    with pytest.raises(ValueError, match="Expected finite numbers in 'sales'"):
        _fit(data.assign(sales=data["sales"].where(data.index > 0, np.inf)))


def test_refuses_data_without_similar_rows() -> None:
    """A copy of the treatment is named, and so is a lack of overlap."""
    data = _chosen(400)
    copied = (data["discount"] == "yes") * 9.0 + data["loyal"] / 100
    with pytest.raises(ValueError, match="'copy' almost gives away 'discount'"):
        _fit(data.assign(copy=copied))
    ignored = _fit(data.assign(copy=copied), roles={"copy": "ignored"})
    assert ignored.effect == pytest.approx(_fit(data).effect)
    # Two inputs that decide the treatment together, but not on their own.
    rng = np.random.default_rng(6)
    data = pd.DataFrame(rng.normal(0, 99, (600, 2)), columns=["a", "b"])
    data["discount"] = (data["a"] + data["b"] > 0).astype(int)
    data["sales"] = rng.normal(size=600)
    odds = linear_model.LogisticRegression(max_iter=1000)
    pair = {"sure": (linear_model.LinearRegression(), odds)}
    model = effects.EffectEstimator("discount", "sales")
    with pytest.raises(ValueError, match="rows are comparable"):
        model.fit(data, learners=pair, n_jobs=1)


def test_true_and_false_outcomes_give_points() -> None:
    """Two outcomes are read as a chance, whatever their type."""
    data = _chosen(400)
    sold = data["sales"] > data["sales"].median()
    numbers = _fit(data.assign(sales=sold.astype(int)))
    words = _fit(data.assign(sales=np.where(sold, "yes", "no")))
    flags = _fit(data.assign(sales=sold))
    assert numbers.effect == flags.effect == words.effect
    assert "the chance of sales=True by" in flags.report()
    assert "percentage points" in flags.report()


def test_works_without_other_columns() -> None:
    """The simplest A/B test has a treatment and an outcome only."""
    data = _chosen(200)[["discount", "sales"]]
    model = effects.EffectEstimator("discount", "sales", random=True)
    model.fit(data, repeats=1, pretend=1, n_jobs=1)
    plain = _row(model, "difference")["effect"]
    assert model.effect == pytest.approx(plain, rel=0.05)
    assert model.hidden_causes().empty
