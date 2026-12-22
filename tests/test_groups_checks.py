# SPDX-License-Identifier: SUL-1.0
"""Checks of groups on items that came later."""

import numpy as np
import pandas as pd
import pytest
from sklearn import cluster

from falak_ml import checks
from falak_ml import groups

_CENTERS = np.array([[30, 200, 2], [60, 900, 10], [45, 300, 25]])


def _people(count, seed, shares=(0.5, 0.3, 0.2), spread=1.0) -> pd.DataFrame:
    """Three kinds of customers that differ in three columns."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(3, count, p=shares)
    noise = rng.normal(size=(count, 3)) * [4, 60, 1.5] * spread
    values = _CENTERS[kind] + noise
    frame = pd.DataFrame(values, columns=["age", "spend", "visits"])
    return frame.assign(who=np.arange(count) + 1000 * seed)


@pytest.fixture(name="model", scope="module")
def _model():
    return groups.GroupFinder(id="who").fit(_people(600, 1), ["k_means"])


def _check(model, data, *names) -> pd.DataFrame:
    result = checks.check_model(model, data, checks=names or None)
    return result.table.set_index("name")


def test_same_kinds_of_people_pass_every_check(model):
    data = pd.concat([_people(300, 2), _people(600, 1).head(100)])
    found = _check(model, data)
    assert found.index.tolist() == checks.checks("groups")["name"].tolist()
    assert (found["status"] == "pass").all()
    assert "0% of the 100 rows known" in found.loc["moves", "finding"]


def test_saved_model_and_file_give_the_same_result(model, tmp_path):
    data = _people(600, 1)
    model.save(tmp_path / "model.falak")
    data.to_csv(tmp_path / "rows.csv", index=False)
    names = ["moves", "shares", "odd", "gaps", "again", "order"]
    stored = checks.check_model(
        tmp_path / "model.falak",
        tmp_path / "rows.csv",
        checks=names,
        trusted=True,
    )
    memory = checks.check_model(model, data, checks=names)
    pd.testing.assert_frame_equal(memory.table, stored.table)


def test_other_shares_are_found(model):
    data = _people(400, 2, shares=(0.2, 0.3, 0.5))
    found = _check(model, data, "shares", "again").sort_index()
    assert found["status"].tolist() == ["pass", "fail"]
    share = (model.predict(data) == 1).mean()
    assert f"holds {share:.0%} now" in found.loc["shares", "finding"]
    # With a handful of people the same change could be luck.
    few = _check(model, data.head(12), "shares").loc["shares"]
    assert few["status"] == "not checked"


def test_people_who_changed_are_counted(model):
    data = _people(600, 1)
    before = model.members().set_index("item")["group"]
    columns, half = ["age", "spend", "visits"], data.index % 2 == 0
    changed = data.copy()
    # Every other person now behaves like somebody else.
    changed.loc[half, columns] = data.loc[::-1, columns].to_numpy()[half]
    now = model.predict(changed)
    moved = (now != before.reindex(now.index)).mean()
    found = _check(model, changed, "moves").loc["moves"]
    assert found["status"] == "fail" and moved > 0.2
    assert found["finding"].startswith(f"{moved:.0%} of the 600 rows")


def test_strange_people_and_vanished_groups_fail(model):
    data = _people(500, 3, spread=5)
    found = _check(model, data, "odd", "gaps")
    assert found.loc["odd", "status"] == "fail"
    assert found.loc["gaps", "status"] != "pass"
    # One crowd between the old centers.
    middle = _people(500, 4)
    rng = np.random.default_rng(0)
    for column, center in zip(["age", "spend", "visits"], _CENTERS.mean(0)):
        middle[column] = center + rng.normal(size=500) * center * 0.3
    found = _check(model, middle, "again", "gaps")
    assert "pass" not in set(found["status"])


def test_one_crowd_has_nothing_to_check():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    model = groups.GroupFinder().fit(data, ["k_means"])
    found = _check(model, data)["status"]
    assert found["moves"] == found["gaps"] == "not checked"
    assert found["odd"] == found["order"] == found["speed"] == "pass"


def test_own_method_and_missing_names():
    data = _people(400, 1).drop(columns="who")
    own = {"mine": cluster.KMeans(n_init=3)}
    model = groups.GroupFinder(groups=3).fit(data, own)
    found = _check(model, data)
    assert "your own method" in found.loc["again", "finding"]
    assert "have no names" in found.loc["moves", "finding"]
    assert found.loc["gaps", "status"] == "pass"


def test_customers_with_newer_purchases():
    """A list of purchases is read the way it was in fit."""
    rng = np.random.default_rng(0)
    rows = []
    for who in range(120):
        often = who % 2
        days = np.sort(rng.integers(0, 300, 30 if often else 4))
        price = 10 if often else 200
        rows.append(
            pd.DataFrame(
                {
                    "customer": f"c{who}",
                    "date": pd.Timestamp("2025-01-01")
                    + pd.to_timedelta(days, "D"),
                    "amount": rng.normal(price, price / 10, len(days)),
                }
            )
        )
    data = pd.concat(rows, ignore_index=True)
    early = data[data["date"] < "2025-08-01"]
    model = groups.GroupFinder(kind="transactions").fit(early, ["k_means"])
    # The same length of history, ten weeks later.
    late = data[data["date"] >= "2025-03-12"]
    found = _check(model, late)
    assert (found["status"] == "pass").all()
    assert "customers known" in found.loc["moves", "finding"]
    # More history means higher counts for everyone.
    longer = _check(model, data, "odd").loc["odd"]
    assert longer["status"] == "fail"
    assert "as many days as in fit" in longer["next_step"]


def test_missing_columns_stop_early(model):
    with pytest.raises(ValueError, match="Missing columns"):
        checks.check_model(model, _people(50, 2).drop(columns="age"))
