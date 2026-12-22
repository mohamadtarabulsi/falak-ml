# SPDX-License-Identifier: SUL-1.0
"""Checks of finished recommendations on later events."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import checks
from falak_ml import recommend


@pytest.fixture(name="events", scope="module")
def _events():
    """Customers who each like one of four shelves with 25 products."""
    rng = np.random.default_rng(0)
    customer = rng.integers(0, 200, 5_000)
    product = customer % 4 * 25 + rng.integers(0, 25, 5_000)
    dates = pd.date_range("2026-01-01", periods=5_000, freq="20min")
    # The names are numbers, which files store as text.
    return pd.DataFrame(
        {"customer": customer, "product": product + 100, "date": dates}
    )


@pytest.fixture(name="model", scope="module")
def _model(events):
    model = recommend.Recommender()
    return model.fit(events[:3_500], ["similar"])


def _status(model, events, **options):
    table = checks.check_model(model, events, **options).table
    return table.set_index("name")["status"]


def test_good_lists_pass_every_check(model, events):
    found = _status(model, events[3_500:])
    assert found.index.tolist() == checks.checks("recommend")["name"].tolist()
    assert (found == "pass").all()


def test_checks_are_listed_before_any_import():
    code = "from falak_ml import checks; print(len(checks.checks('recommend')))"
    found = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(found.stdout) > 0


def test_score_matches_a_plain_count(model, events):
    later = events[3_500:]
    bought = events[:3_500].groupby("customer")["product"].agg(set)
    total, tested = 0.0, 0
    for customer, rows in later.groupby("customer"):
        wanted = set(rows["product"]) - bought.get(customer, set())
        if not wanted:
            continue
        shown = model.recommend(customer)["item"]
        places = 1 / np.log2(np.arange(10) + 2)
        hits = sum(places[i] for i, item in enumerate(shown) if item in wanted)
        total += hits / places[: len(wanted)].sum()
        tested += 1
    table = checks.check_model(model, later, checks=["baseline"]).table
    expected = f"an NDCG of {total / tested:.3f} on what {tested} customers"
    assert expected in table["finding"].iat[0]


def test_saved_model_and_file_give_the_same_result(model, events, tmp_path):
    model.save(tmp_path / "model.falak")
    events[3_500:].to_csv(tmp_path / "later.csv", index=False)
    names = ["seen", "baseline", "items", "variety", "repeat"]
    memory = checks.check_model(model, events[3_500:], checks=names).table
    stored = checks.check_model(
        tmp_path / "model.falak",
        tmp_path / "later.csv",
        checks=names,
        trusted=True,
    ).table
    pd.testing.assert_frame_equal(stored, memory)


def test_problems_are_named(events):
    later = events[3_000:].copy()
    later.loc[later.index[::2], "product"] += 1_000
    popular = recommend.Recommender().fit(events[:3_500], ["popular"])
    found = _status(popular, later)
    assert found[found == "fail"].index.tolist() == [
        "seen",
        "baseline",
        "items",
    ]


def test_same_lists_for_everyone_fail():
    dates = pd.date_range("2026-01-01", periods=600, freq="h")
    events = pd.DataFrame({"customer": range(600), "item": 1, "time": dates})
    events["item"] = np.arange(600) % 20
    algorithm = recommend.Pipeline([list(range(20))], score="order")
    algorithm.fit(events[:300])
    assert _status(algorithm, events[300:])["variety"] == "fail"


def test_few_customers_are_not_judged(model, events):
    found = _status(model, events[3_500:].head(20))
    assert found["baseline"] == "not checked"


def test_slow_and_restless_code_fails(events):
    rng = np.random.default_rng()

    def shuffled(known, customers, count):
        rows = [
            pd.DataFrame(
                {"customer": customer, "item": rng.permutation(known["item"])}
            ).head(count)
            for customer in customers
        ]
        return pd.concat(rows)

    algorithm = recommend.Pipeline([shuffled], score="order")
    algorithm.fit(events[:3_500])
    found = _status(algorithm, events[3_500:4_000], slowest=1e-9)
    assert found["repeat"] == "fail"
    assert found["speed"] == "fail"
