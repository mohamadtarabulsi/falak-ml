# SPDX-License-Identifier: SUL-1.0
"""Checks predictions of who reacts to a treatment."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import effects
from falak_ml.effects import _nuisances
from falak_ml.effects import _uplift_curve
from falak_ml.effects import _uplift_learners

_LINES = {
    "lines": (
        linear_model.LinearRegression(),
        linear_model.LogisticRegression(),
    )
}


def _mailed(count: int = 1200, seed: int = 0, differs: bool = True):
    """Raises sales by 2 for half of the rows and lowers them by 1 else."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(-1, 1, count)
    size = rng.normal(size=count)
    mail = rng.integers(0, 2, count)
    truth = np.where(age > 0, 2.0, -1.0) if differs else np.full(count, 0.5)
    sales = 10 + size + mail * truth + rng.normal(size=count)
    data = pd.DataFrame(
        {"age": age, "size": size, "mail": mail, "sales": sales}
    )
    return data, truth


def _fit(data, models=None, **options):
    model = effects.UpliftPredictor("mail", "sales", random=True, **options)
    return model.fit(data, models, learners=_LINES, folds=3, n_jobs=1)


def test_finds_who_reacts() -> None:
    """Predictions on new rows follow the planted effect."""
    data, _ = _mailed()
    model = _fit(data)
    fresh, truth = _mailed(1000, seed=9)
    found = model.predict(fresh.drop(columns=["mail", "sales"]))
    assert np.mean((found > 0) == (truth > 0)) > 0.93
    assert np.mean((found - truth) ** 2) < 0.4
    values = model.policies().set_index("treat")["value"]
    assert values["chosen"] == pytest.approx(1, abs=0.2)
    assert values["everyone"] == pytest.approx(0.5, abs=0.2)
    ranked = model.rank(fresh)
    assert ranked["expected_change"].is_monotonic_decreasing
    assert (ranked["treat"] == (ranked["expected_change"] > 0)).all()


def test_says_when_everyone_reacts_alike() -> None:
    """Without differences the simple baseline should be hard to beat."""
    data, _ = _mailed(differs=False)
    model = _fit(data)
    board = model.leaderboard().set_index("model")
    # A clear gain would be a false discovery.
    assert (board["gain"] < 0.1).all()
    assert model.predict(data).std() < 0.35


def test_lower_goal_flips_the_order() -> None:
    """The rows whose outcome falls most come first."""
    data, _ = _mailed()
    model = _fit(data, ["t_learner"], goal="lower")
    ranked = model.rank(data)
    assert ranked["expected_change"].iat[0] < 0
    assert ranked["age"].head(300).mean() < 0
    raised = _fit(data, ["t_learner"])
    np.testing.assert_allclose(
        model.predict(data), raised.predict(data), atol=1e-6
    )


def test_curve_matches_a_plain_loop() -> None:
    """The gain of the best share is a sum over the chosen rows."""
    rng = np.random.default_rng(4)
    pulls, place = rng.normal(size=200), (np.arange(200) + 1) / 200
    table = _uplift_curve.curve(pulls, place, 0.9)
    for row in table.itertuples():
        chosen = pulls[: round(row.share * 200)]
        assert row.effect == pytest.approx(sum(chosen) / 200)
        assert row.at_random == pytest.approx(len(chosen) / 200 * pulls.mean())
    shares = [
        sum(pulls[:count]) / 200 - count / 200 * pulls.mean()
        for count in range(1, 201)
    ]
    area = _uplift_curve.area(pulls, place).effect
    assert area == pytest.approx(np.mean(shares), abs=1e-9)


def test_policies_match_a_plain_loop() -> None:
    """Only rows expected to beat the cost are treated and paid for."""
    pulls = np.array([5.0, -1.0, 3.0, 0.5])
    expected = np.array([4.0, 3.0, 0.5, 2.5])
    table = _uplift_curve.policies(pulls, expected, 2.0, 0.9)
    values = table.set_index("treat")["value"]
    assert values["chosen"] == pytest.approx((3 - 3 - 1.5) / 4)
    assert values["everyone"] == pytest.approx(pulls.mean() - 2)
    assert values["random"] == pytest.approx(0.75 * (pulls.mean() - 2))
    place = _uplift_curve.places(expected, np.array([0, 0, 1, 1]))
    assert place.tolist() == [0.5, 1.0, 1.0, 0.5]


def test_leftover_lines_match_least_squares() -> None:
    """The R learner solves one regression of leftovers on leftovers."""
    rng = np.random.default_rng(2)
    inputs = pd.DataFrame({"age": rng.normal(size=300)})
    chance = 1 / (1 + np.exp(-inputs["age"].to_numpy()))
    treatment = (rng.uniform(size=300) < chance).astype(float)
    outcome = rng.normal(size=300) + treatment * inputs["age"].to_numpy() ** 2
    low, high = rng.normal(size=(2, 300))
    guesses = _nuisances.Guesses(low, high, chance)
    lesson = _uplift_learners.Lesson(
        inputs, treatment, outcome, guesses, np.zeros(300)
    )
    model = _uplift_learners.Leftover(linear_model.LinearRegression())
    found = model.fit(lesson).predict(inputs)
    line = np.column_stack([np.ones(300), inputs["age"]])
    left = outcome - (chance * high + (1 - chance) * low)
    design = line * (treatment - chance)[:, None]
    slopes = np.linalg.lstsq(design, left, rcond=None)[0]
    np.testing.assert_allclose(found, line @ slopes)


def test_scores_use_unseen_rows() -> None:
    """No model is asked about a row that it was trained on."""

    class Nosy:
        """Remembers its rows."""

        def fit(self, inputs, treated, outcome):
            """Keeps one number that differs in every row."""
            assert len(treated) == len(outcome)
            self.seen = set(inputs["size"])
            return self

        def predict(self, inputs):
            """Stops if a row comes back."""
            assert not self.seen & set(inputs["size"])
            return np.zeros(len(inputs))

    _fit(_mailed(300)[0], {"nosy": Nosy()})


def test_own_model_and_saved_file(tmp_path) -> None:
    """A user's model competes, and a reopened file predicts the same."""

    class Rule:
        """Expects 2 for positive ages and -1 for the others."""

        def fit(self, inputs, treated, outcome):
            """Learns nothing."""
            assert len(inputs) == len(treated) == len(outcome)
            return self

        def predict(self, inputs):
            """Returns the truth."""
            return np.where(np.asarray(inputs["age"]) > 0, 2.0, -1.0)

    data, _ = _mailed()
    model = _fit(data, {"rule": Rule()})
    board = model.leaderboard()
    assert board.loc[board["used"], "model"].iat[0] in ("rule", "blend")
    assert model.predict(data).corr(pd.Series(_mailed()[1])) > 0.99
    model = _fit(data, ["r_learner"])
    model.save(tmp_path / "who.falak")
    opened = effects.UpliftPredictor.load(tmp_path / "who.falak", trusted=True)
    pd.testing.assert_series_equal(opened.predict(data), model.predict(data))


def test_messages() -> None:
    """Wrong input stops with a clear message."""
    data, _ = _mailed(200)
    with pytest.raises(ValueError, match="Expected goal"):
        effects.UpliftPredictor("mail", "sales", goal="up")
    amounts = data.assign(mail=np.arange(200) / 7)
    with pytest.raises(ValueError, match="holds amounts"):
        effects.UpliftPredictor("mail", "sales").fit(amounts)
    model = _fit(data, ["t_learner"])
    with pytest.raises(ValueError, match="Missing columns: .'age'"):
        model.predict(data.drop(columns="age"))
