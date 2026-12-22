# SPDX-License-Identifier: SUL-1.0
"""Tests how the number of groups is chosen on harder planted tables."""

import numpy as np
import pandas as pd
import pytest
from sklearn import datasets
from sklearn import metrics

from falak_ml import groups
from falak_ml.groups import _scales

_LETTERS = np.array(list("abcdefgh"))


def _found(frame, models=None):
    """Returns the group of each row."""
    return groups.GroupFinder().fit(frame, models).members()["group"]


def _crowds(centers, rows, rng):
    """Returns rows around each center and the center of each row."""
    kind = np.repeat(np.arange(len(centers)), rows)
    points = np.asarray(centers, dtype=float)[kind]
    return points + rng.normal(size=points.shape), kind


@pytest.mark.parametrize("model", ["hdbscan", "spectral"])
def test_bent_groups_are_followed(model):
    points, kind = datasets.make_moons(400, noise=0.05, random_state=0)
    frame = pd.DataFrame(points, columns=["a", "b"])
    assert metrics.adjusted_rand_score(kind, _found(frame, [model])) > 0.95


def test_no_cut_through_bent_groups():
    # K-means finds a small gap in these moons too.
    points, kind = datasets.make_moons(400, noise=0.07, random_state=0)
    frame = pd.DataFrame(points, columns=["a", "b"])
    found = _found(frame, ["k_means", "hdbscan"])
    assert metrics.adjusted_rand_score(kind, found) > 0.95


def test_mixture_separates_slanted_groups():
    rng = np.random.default_rng(1)
    points, kind = _crowds([[0, -3], [0, 3]], 300, rng)
    points = points * [6, 1] @ [[1, 1], [-1, 1]]
    frame = pd.DataFrame(points, columns=["a", "b"])
    found = _found(frame, ["gaussian_mixture"])
    assert metrics.adjusted_rand_score(kind, found) > 0.9


def test_focused_finds_groups_among_irrelevant_columns():
    rng = np.random.default_rng(2)
    points, kind = _crowds([[0, 0], [6, 0], [0, 6]], 150, rng)
    noise = rng.normal(size=(len(points), 18))
    frame = pd.DataFrame(np.column_stack([points, noise])).add_prefix("x")
    assert metrics.adjusted_rand_score(kind, _found(frame)) > 0.95


def test_three_crowds_are_not_two_groups():
    # Any two of them can be joined, so halves of the rows disagree.
    rng = np.random.default_rng(1)
    points, kind = _crowds([[0, 0], [8, 0], [4, 6.93]], 100, rng)
    frame = pd.DataFrame(points, columns=["a", "b"])
    assert metrics.adjusted_rand_score(kind, _found(frame, ["ward"])) > 0.95
    finder = groups.GroupFinder(groups=2).fit(frame, ["ward"])
    assert "these are not natural groups" in finder.report()


def test_groups_of_unequal_size():
    rng = np.random.default_rng(3)
    large, small = rng.normal(size=(540, 3)), rng.normal(size=(60, 3)) + 5
    frame = pd.DataFrame(np.vstack([large, small]), columns=list("abc"))
    kind = np.arange(600) >= 540
    assert metrics.adjusted_rand_score(kind, _found(frame)) > 0.95


def test_answers_alone_can_form_groups():
    rng = np.random.default_rng(4)
    kind = rng.integers(0, 3, 400)
    homes = np.array([rng.permutation(5)[:3] for _ in range(6)])
    answers = np.where(
        rng.random((400, 6)) < 0.85,
        homes[:, kind].T,
        rng.integers(0, 5, (400, 6)),
    )
    frame = pd.DataFrame(_LETTERS[answers]).add_prefix("question ")
    assert metrics.adjusted_rand_score(kind, _found(frame)) > 0.9
    for name in frame:
        frame[name] = rng.permutation(frame[name])
    assert _found(frame).eq(1).all()


def test_a_category_and_its_coarser_copy_are_no_groups():
    rng = np.random.default_rng(2)
    levels = {"plan": 2, "size": 2, "color": 3, "city": 4}
    frame = pd.DataFrame(
        {name: rng.integers(0, count, 400) for name, count in levels.items()}
    )
    frame["region"] = frame["city"] // 2
    frame = frame.apply(lambda column: _LETTERS[column])
    assert _found(frame, ["ward"]).eq(1).all()


@pytest.mark.parametrize("seed", range(2))
def test_a_pile_of_zeros_is_no_group(seed):
    rng = np.random.default_rng(seed)
    values = rng.lognormal(size=(500, 4))
    values[rng.random((500, 4)) < [0.1, 0.3, 0.5, 0.2]] = 0
    frame = pd.DataFrame(values, columns=list("abcd"))
    assert _found(frame).eq(1).all()


def test_copies_of_a_column_do_not_outvote_the_rest():
    rng = np.random.default_rng(5)
    points, kind = _crowds([[0, 0], [0, 7]], 200, rng)
    frame = pd.DataFrame(points, columns=["noise", "useful"])
    for copy in range(6):
        frame[f"copy {copy}"] = frame["noise"] * (copy + 2)
    assert metrics.adjusted_rand_score(kind, _found(frame)) > 0.95


@pytest.mark.parametrize(
    "first, halves, every",
    [(0.3, 0.3, 0.5), (0.5, 0.5, None), (0.3, 0.5, None)],
    ids=["all rows are better", "all rows are lost", "first half is worse"],
)
def test_final_groups_come_from_the_best_fit(first, halves, every):
    rng = np.random.default_rng(0)
    points, kind = _crowds([[0, 0], [8, 0]], 150, rng)
    calls = []

    def cut(rows, _):
        """Cuts at a share of the range. None mixes up the groups."""
        calls.append(len(rows))
        share = first if len(calls) == 1 else halves
        share = every if len(rows) > 150 else share
        if share is None:
            return np.arange(len(rows)) % 2
        low, high = rows[:, 0].min(), rows[:, 0].max()
        return (rows[:, 0] > low + share * (high - low)).astype(int)

    frame = pd.DataFrame(points, columns=["a", "b"])
    finder = groups.GroupFinder(groups=2).fit(frame, {"mine": cut})
    found = finder.members()["group"]
    assert max(calls) > 150
    assert metrics.adjusted_rand_score(kind, found) > 0.98


def test_numbers_follow_the_size_beyond_the_sample():
    # Close enough that a sample of 4,000 rows can end in another order.
    rng = np.random.default_rng(6)
    sizes = [1500, 1480, 1490]
    points, _ = _crowds([[0, 0], [9, 0], [0, 9]], sizes, rng)
    frame = pd.DataFrame(points, columns=["a", "b"])
    finder = groups.GroupFinder().fit(frame, ["k_means"])
    assert finder.sizes().tolist() == [1500, 1490, 1480]


def test_same_seed_gives_the_same_groups_in_any_row_order():
    rng = np.random.default_rng(7)
    points, kind = _crowds([[0, 0], [5, 0], [0, 5]], 100, rng)
    frame = pd.DataFrame(points, columns=["a", "b"])
    finder = groups.GroupFinder().fit(frame)
    again = groups.GroupFinder().fit(frame)
    pd.testing.assert_frame_equal(finder.map(), again.map())
    scores = ["model", "groups", "stability", "surety", "chosen"]
    pd.testing.assert_frame_equal(
        finder.leaderboard()[scores], again.leaderboard()[scores]
    )
    mixed = frame.sample(frac=1, random_state=0)
    found = _found(mixed)
    assert metrics.adjusted_rand_score(kind[mixed.index], found) > 0.97


def test_a_column_that_falls_into_parts_has_more_say():
    rng = np.random.default_rng(8)
    crowd = rng.normal(size=4000)
    parts = crowd + 8 * rng.integers(0, 3, 4000)
    assert _scales.say(crowd, 3) == pytest.approx(1, abs=0.05)
    assert _scales.say(parts, 3) == pytest.approx(2.5, abs=0.1)
    assert _scales.say(np.round(crowd), 3) == 1
    assert _scales.say(np.ones(10), 3) == 1


def test_cut_matches_every_possible_place():
    values = np.sort(np.random.default_rng(9).exponential(size=40))
    total = np.square(values - values.mean()).sum()
    gains = [
        total
        - values[:place].var() * place
        - values[place:].var() * (40 - place)
        for place in range(1, 40)
    ]
    gain, place = _scales._cut(values)  # pylint: disable=protected-access
    assert place == np.argmax(gains) + 1
    assert gain == pytest.approx(max(gains))


def test_a_function_must_return_one_group_per_row():
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 2)))
    finder = groups.GroupFinder(groups=2)
    with pytest.raises(ValueError, match="Expected one group for each of"):
        finder.fit(frame.add_prefix("x"), {"mine": lambda *_: np.zeros(3)})
