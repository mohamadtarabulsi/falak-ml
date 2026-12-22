# SPDX-License-Identifier: SUL-1.0
"""Tests groups of table rows against planted answers."""

import argparse

import numpy as np
import pandas as pd
import pytest
from sklearn import cluster
from sklearn import metrics

from falak_ml import groups
from falak_ml._commands import groups as command
from falak_ml.forecast import objects
from falak_ml.groups import _medoids


def _planted(rows=300, seed=0):
    """Returns three clear customer types and the type of each row."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(3, size=rows, p=[0.5, 0.3, 0.2])
    frame = pd.DataFrame(
        {
            "customer": [f"c{row}" for row in range(rows)],
            "visits": rng.normal(np.array([5, 40, 40])[kind], 3),
            "spend": rng.normal(np.array([20, 20, 90])[kind], 4),
            "same": 1,
        }
    )
    return frame, kind


@pytest.fixture(name="fitted", scope="module")
def _fitted():
    frame, kind = _planted()
    finder = groups.GroupFinder("customer").fit(
        frame, ["k_means", "gaussian_mixture"]
    )
    return finder, frame, kind


def test_finds_planted_groups_and_numbers_them_by_size(fitted):
    finder, frame, kind = fitted
    labels = finder.members()["group"]
    assert metrics.adjusted_rand_score(kind, labels) > 0.99
    assert finder.sizes().index.tolist() == [1, 2, 3]
    assert finder.sizes().is_monotonic_decreasing
    assert finder.leaderboard()["chosen"].tolist().count(True) == 1
    new, truth = _planted(seed=5)
    assert metrics.adjusted_rand_score(truth, finder.predict(new)) > 0.99
    assert finder.predict(frame).tolist() == labels.tolist()
    assert finder.predict(frame.head(1)).tolist() == labels[:1].tolist()
    assert finder.predict(frame.head(0)).empty


def test_report_names_what_sets_groups_apart(fitted):
    finder, frame, kind = fitted
    text = finder.report()
    assert text.startswith("3 groups in 300 rows")
    assert "Left out: same (has the same value in every row)." in text
    table = finder.differences().set_index(["group", "column"])
    inner = np.sort(frame.loc[kind == 2, "spend"])
    cut = len(inner) // 10
    usual = table.loc[(3, "spend"), "inside"]
    assert usual == pytest.approx(inner[cut:-cut].mean())
    assert table.loc[(3, "spend"), "times"] == pytest.approx(
        usual / table.loc[(3, "spend"), "outside"]
    )
    first, _, third = finder.describe()
    assert first.startswith("Group 1, ") and "visits is low" in first
    assert "spend is" in third and "times the usual" in third


def test_values_around_zero_are_not_compared_by_ratio():
    frame, _ = _planted()
    frame["change"] = frame.pop("spend") - 25
    finder = groups.GroupFinder("customer").fit(frame, ["k_means"])
    assert "change is high" in finder.describe()[2]
    assert finder.differences()["times"].isna().any()


@pytest.mark.parametrize("seed", range(3))
def test_one_crowd_stays_one_group(seed):
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(3, 3))
    frame = pd.DataFrame(rng.normal(size=(300, 3)) @ mix, columns=list("abc"))
    frame["d"] = rng.exponential(size=300)
    finder = groups.GroupFinder().fit(frame, ["k_means", "ward"])
    assert finder.sizes().to_dict() == {1: 300}
    assert "There are no clear groups" in finder.report()
    assert finder.leaderboard().loc[0, "model"] == "one group"
    assert finder.predict(frame).eq(1).all()


def test_exact_number_is_used_with_a_warning_in_the_report():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(200, 2)), columns=list("ab"))
    finder = groups.GroupFinder(groups=4).fit(frame, ["k_means"])
    assert len(finder.sizes()) == 4
    assert "these are not natural groups" in finder.report()


def test_mixed_columns_gaps_and_input_stay_untouched():
    frame, kind = _planted(400, seed=2)
    rng = np.random.default_rng(3)
    frame["city"] = np.array(["Rome", "Oslo", None], dtype=object)[kind]
    frame.loc[rng.random(400) < 0.15, "spend"] = np.nan
    before = frame.copy(deep=True)
    finder = groups.GroupFinder("customer").fit(frame, ["k_means"])
    pd.testing.assert_frame_equal(frame, before)
    labels = finder.members()["group"]
    assert metrics.adjusted_rand_score(kind, labels) > 0.95


def test_outlier_is_listed_and_forms_no_group():
    frame, kind = _planted()
    frame.loc[7, ["visits", "spend"]] = [900, 900]
    finder = groups.GroupFinder("customer").fit(frame, ["k_means"])
    assert finder.outliers().loc[0, "item"] == "c7"
    labels = finder.members()["group"]
    assert metrics.adjusted_rand_score(kind, labels) > 0.97


def test_own_models_match_the_catalog():
    frame, _ = _planted()

    def divide(points, count):
        model = cluster.KMeans(count, n_init=5, random_state=0)
        return model.fit_predict(points)

    own = {"sklearn": cluster.KMeans(), "function": divide}
    finder = groups.GroupFinder("customer", groups=3)
    expected = finder.fit(frame, ["k_means"]).predict(frame)
    for name, model in own.items():
        found = finder.fit(frame, {name: model}).predict(frame)
        assert metrics.adjusted_rand_score(expected, found) == 1


def test_save_and_load(fitted, tmp_path):
    finder, frame, _ = fitted
    finder.save(tmp_path / "groups.falak")
    opened = groups.GroupFinder.load(tmp_path / "groups.falak", trusted=True)
    pd.testing.assert_series_equal(opened.predict(frame), finder.predict(frame))
    assert opened.report() == finder.report()


def test_plot_draws_every_item_in_the_color_of_its_group(fitted):
    pytest.importorskip("matplotlib")
    finder, _, _ = fitted
    axes = finder.plot().axes[0]
    drawn = [len(part.get_offsets()) for part in axes.collections]
    assert drawn == finder.sizes().tolist()
    assert axes.get_title() == "3 groups of rows"


def test_wrong_group_and_wrong_file_are_refused(fitted, tmp_path):
    finder, frame, _ = fitted
    assert finder.members(2)["group"].eq(2).all()
    with pytest.raises(ValueError, match="from 1 to 3"):
        finder.members(4)
    objects.save_object(frame, tmp_path / "other.falak")
    with pytest.raises(ValueError, match="saved GroupFinder"):
        groups.GroupFinder.load(tmp_path / "other.falak", trusted=True)


def test_add_to_repeats_the_group_on_every_row(fitted):
    finder, _, _ = fitted
    orders = pd.DataFrame({"customer": ["c1", "c0", "c1", "new"]})
    given = finder.members().set_index("item")["group"]
    added = finder.add_to(orders)
    assert added["group"].tolist()[:3] == given[["c1", "c0", "c1"]].tolist()
    assert added["group"].isna().tolist() == [False, False, False, True]
    flags = finder.add_to(orders, flags=True)[["group 2", "group 3"]]
    assert (flags.iloc[:3].sum(axis=1) == (added["group"][:3] > 1)).all()
    assert list(orders) == ["customer"]


def test_k_medoids_matches_every_possible_choice():
    rng = np.random.default_rng(4)
    points = rng.normal(size=(18, 2))
    apart = np.abs(points[:, None] - points[None]).sum(axis=2)
    pairs = [(a, b) for a in range(18) for b in range(a)]
    least = min(apart[list(pair)].min(axis=0).sum() for pair in pairs)
    costs = []
    for seed in range(5):
        labels, centers = _medoids.k_medoids(apart, 2, seed)
        assert (apart[centers].argmin(axis=0) == labels).all()
        costs.append(apart[centers].min(axis=0).sum())
    assert min(costs) == pytest.approx(least)


@pytest.mark.parametrize(
    "options, models, message",
    [
        ({}, ["k_meens"], "Pick from"),
        ({}, ["dtw"], "needs series"),
        ({"groups": 3}, ["hdbscan"], "decides the number"),
        ({}, {"mine": 3}, "scikit-learn clusterer"),
        ({"time": "nope"}, None, "Missing columns"),
        ({"kind": "tables"}, None, "Expected kind"),
    ],
)
def test_wrong_input_says_what_to_do(options, models, message):
    frame, _ = _planted(40)
    with pytest.raises(ValueError, match=message):
        groups.GroupFinder(**options).fit(frame, models)


def test_too_few_rows_and_missing_columns(fitted):
    frame, _ = _planted(10)
    with pytest.raises(ValueError, match="at least 20"):
        groups.GroupFinder().fit(frame)
    with pytest.raises(ValueError, match="Missing columns: \\['spend'\\]"):
        fitted[0].predict(frame.drop(columns="spend"))
    with pytest.raises(ValueError, match="Call fit first"):
        groups.GroupFinder().report()


def test_command_writes_a_new_folder(tmp_path, capsys):
    frame, kind = _planted()
    frame.to_csv(tmp_path / "shops.csv", index=False)
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    path = str(tmp_path / "shops.csv")
    args = parser.parse_args([path, "--id", "customer", "--models", "k_means"])
    command.execute(args)
    assert "3 groups in 300 rows" in capsys.readouterr().out
    members = pd.read_csv(tmp_path / "shops-groups" / "members.csv")
    assert metrics.adjusted_rand_score(kind, members["group"]) > 0.99
    with pytest.raises(ValueError, match="already exists"):
        command.execute(args)
