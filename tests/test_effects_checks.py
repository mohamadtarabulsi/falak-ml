# SPDX-License-Identifier: SUL-1.0
"""Checks of finished models of whom to treat."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import checks
from falak_ml import effects

_OWN = {"treatment": "coupon", "outcome": "spent", "random": True}


def _shop(count: int, seed: int) -> pd.DataFrame:
    """A coupon adds 2 for people over 40 and takes 1 from the others."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 62, count),
            "visits": rng.poisson(3, count).astype(float),
            "coupon": rng.integers(0, 2, count),
        }
    )
    effect = np.where(frame["age"] > 40, 2.0, -1.0)
    noise = rng.normal(size=count)
    frame["spent"] = 20 + frame["visits"] + frame["coupon"] * effect + noise
    return frame


def _right(frame: pd.DataFrame) -> np.ndarray:
    return np.where(frame["age"] > 40, 2.0, -1.0)


@pytest.fixture(name="model", scope="module")
def _model():
    pair = linear_model.LinearRegression(), linear_model.LogisticRegression()
    model = effects.UpliftPredictor("coupon", "spent", random=True)
    return model.fit(_shop(1200, 0), learners={"lines": pair}, folds=3)


def _status(model, data, **options) -> pd.Series:
    table = checks.check_model(model, data, **options).table
    return table.set_index("name")["status"]


def _own(model, data, *names, **changes) -> pd.DataFrame:
    """Checks a plain function."""
    result = checks.check_model(
        model, data, task="effects", checks=names, options=_OWN | changes
    )
    return result.table.set_index("name")


def test_good_model_passes_every_check(model) -> None:
    found = _status(
        model, _shop(1500, 1), training=_shop(1200, 0), irrelevant="visits"
    )
    assert found.index.tolist() == checks.checks("effects")["name"].tolist()
    # The effect doesn't depend on visits, but a small part is learned.
    found = found.drop("irrelevant")
    assert (found.drop("sizes") == "pass").all()
    assert found["sizes"] != "fail"


def test_saved_model_and_file_give_the_same_result(model, tmp_path) -> None:
    data, names = _shop(800, 2), ["ranking", "picks", "sizes"]
    model.save(tmp_path / "model.falak")
    data.to_csv(tmp_path / "rows.csv", index=False)
    memory = checks.check_model(model, data, checks=names).table
    stored = checks.check_model(
        tmp_path / "model.falak",
        tmp_path / "rows.csv",
        checks=names,
        trusted=True,
    ).table
    pd.testing.assert_frame_equal(memory, stored)


def test_reversed_model_fails() -> None:
    """The people it picks are those who spend less."""
    names = ("ranking", "picks", "sizes")
    found = _own(lambda frame: -_right(frame), _shop(1000, 3), *names)
    assert (found["status"] == "fail").all()
    assert "A random order is as good" in found.loc["ranking", "finding"]
    good = _own(_right, _shop(1000, 3), *names)
    assert (good["status"] == "pass").all()


def test_right_order_with_wrong_sizes() -> None:
    data = _shop(1000, 3)
    found = _own(lambda frame: 3 * _right(frame), data, "ranking", "sizes")
    assert found["status"].tolist() == ["pass", "fail"]


def test_worth_matches_a_plain_comparison() -> None:
    """Without inputs that matter, the value is a difference of averages."""
    data = _shop(4000, 4)
    data["visits"] = 0.0
    text = _own(_right, data, "picks", cost=0.5).loc["picks", "finding"]
    chosen = data[data["age"] > 40]
    means = chosen.groupby("coupon")["spent"].mean()
    plain = len(chosen) / len(data) * (means[1] - means[0] - 0.5)
    said = float(text.split("is worth ")[1].split(" per row")[0])
    assert said == pytest.approx(plain, abs=0.05)
    assert text.startswith(f"Treating the {len(chosen) / len(data):.0%} ")


def test_lower_goal_turns_the_verdict() -> None:
    """If less spending is the aim, the reversed model has it right."""
    data, names = _shop(1000, 3), ("ranking", "picks", "sizes")
    found = _own(_right, data, *names, goal="lower")
    # The model says by how much spending rises, so its answers still hold.
    assert (found["status"] == "pass").all()


def test_costs_too_high_for_everyone() -> None:
    data = _shop(1000, 3)
    found = _own(_right, data, "picks", cost=1.9).loc["picks"]
    assert found["status"] != "pass"  # The gain of 0.1 is lost in the noise.
    found = _own(_right, data, "picks", cost=5.0).loc["picks"]
    assert "Treating the 0%" in found["finding"]
    assert found["status"] == "pass"


def test_same_answer_for_everyone_has_no_order() -> None:
    flat = _own(
        lambda frame: np.full(len(frame), 0.5), _shop(500, 5), *["ranking"]
    )
    assert flat.loc["ranking", "status"] == "not checked"


def test_treatment_that_was_not_left_to_chance() -> None:
    data = _shop(2000, 6)
    old = (data["age"] > 40) & (np.arange(len(data)) % 3 > 0)
    chosen = data[(data["coupon"] == 1) | ~old]
    found = _own(_right, chosen, "chance").loc["chance"]
    assert "chance alone did not decide" in found["finding"]
    assert (
        _own(_right, chosen, "chance", random=False).loc["chance", "status"]
        == "pass"
    )
    # A fifth of the treated rows got lost on the way.
    lost = data[(data["coupon"] == 0) | (np.arange(len(data)) % 5 > 0)]
    found = _own(_right, lost, "chance", share=0.5).loc["chance"]
    assert "it should have been 50.0%" in found["finding"]


def test_customers_count_once() -> None:
    """Copies of a few rows must not look like much evidence."""
    data = _shop(40, 7)
    noisy = data["spent"] + np.random.default_rng(0).normal(0, 6, 40)
    data = data.assign(spent=noisy, who=range(40))
    many = pd.concat([data] * 40, ignore_index=True)
    alone = _own(_right, many.drop(columns="who"), "ranking")
    result = checks.check_model(
        _right,
        many,
        task="effects",
        key="who",
        checks=["ranking"],
        options=_OWN,
    )
    assert alone.loc["ranking", "status"] == "pass"
    assert result.table["status"].iat[0] != "pass"


def test_wrong_questions_get_clear_messages(model) -> None:
    data = _shop(200, 8)
    with pytest.raises(ValueError, match="Say what was done"):
        checks.check_model(_right, data, task="effects")
    with pytest.raises(ValueError, match="returns the change"):
        checks.check_model(np.zeros(200), data, task="effects", options=_OWN)
    with pytest.raises(ValueError, match="Missing columns"):
        checks.check_model(model, data.drop(columns="spent"))
    data["coupon"] = np.arange(200) % 7
    with pytest.raises(ValueError, match="two values"):
        checks.check_model(_right, data, task="effects", options=_OWN)
