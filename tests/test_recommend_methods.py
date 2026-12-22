# SPDX-License-Identifier: SUL-1.0
"""Checks methods and measures against slow independent versions."""

import math

import hypothesis
import hypothesis.strategies
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from falak_ml.recommend import _alike
from falak_ml.recommend import _chances
from falak_ml.recommend import _context
from falak_ml.recommend import _ease
from falak_ml.recommend import _events
from falak_ml.recommend import _linked
from falak_ml.recommend import _metrics
from falak_ml.recommend import _scores
from falak_ml.recommend import _simple
from falak_ml.recommend import _steps


def _context_of(seed=0, count=400, customers=30, items=20):
    """Makes random events with repeated pairs."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(
        {
            "customer": rng.integers(0, customers, count),
            "item": rng.integers(0, items, count),
            "time": rng.random(count) * 50,
        }
    )
    log = _events.read(table, {})[0]
    return _context.Context(log)


def _full(context, method) -> np.ndarray:
    """Writes out all scores of a method."""
    customers = np.arange(context.log.shape[0])
    rows, items = map(np.ravel, np.indices(context.log.shape))
    scores = context.fitted(method).scores(customers)
    return scores.at(rows, items).reshape(context.log.shape)


def _histories(log) -> list[list[tuple[int, float]]]:
    """Lists the items and times of each customer in order."""
    found = [[] for _ in range(log.shape[0])]
    for customer, item, moment in zip(log.customer, log.item, log.time):
        found[customer].append((item, moment))
    return found


def _slow_measure(lists, answers, count, known):
    ndcg, hit, recall = [], [], []
    for shown, wanted in zip(lists, answers):
        gain = 0.0
        for place, item in enumerate(shown[:count]):
            if item in wanted:
                gain += 1 / math.log2(place + 2)
        ideal = sum(
            1 / math.log2(place + 2) for place in range(min(count, len(wanted)))
        )
        found = len(set(shown[:count]) & wanted)
        ndcg.append(gain / ideal)
        hit.append(found > 0)
        recall.append(found / len(wanted))
    overlaps = [
        len(set(one[:count]) & set(two[:count])) / count
        for first, one in enumerate(lists)
        for second, two in enumerate(lists)
        if first != second
    ]
    shown = {item for one in lists for item in one[:count]}
    return {
        "ndcg": np.mean(ndcg),
        "hit_rate": np.mean(hit),
        "recall": np.mean(recall),
        "coverage": len(shown) / known,
        "variety": 1 - np.mean(overlaps),
    }


@pytest.mark.parametrize("seed", range(5))
def test_measures_match_a_plain_loop(seed):
    rng = np.random.default_rng(seed)
    lists = [list(rng.permutation(30)[: rng.integers(0, 9)]) for _ in range(12)]
    answers = [
        set(rng.permutation(30)[: rng.integers(1, 12)]) for _ in range(12)
    ]
    table = np.zeros((12, 30), dtype=np.float32)
    for row, wanted in enumerate(answers):
        table[row, list(wanted)] = 1
    shown = [one[:5] for one in lists]
    lengths = [len(one) for one in shown]
    picks = _scores.Picks(
        np.repeat(np.arange(12), lengths),
        np.array([item for one in shown for item in one], dtype=np.int64),
        np.ones(sum(lengths)),
    )
    fast = _metrics.measure(picks, sparse.csr_matrix(table), 5, 30)
    assert fast == pytest.approx(_slow_measure(lists, answers, 5, 30))


@pytest.mark.parametrize("kind", ["cosine", "jaccard"])
def test_similarity_matches_sets_of_customers(kind, monkeypatch):
    monkeypatch.setattr(_linked, "_PAIRS", 700)
    context = _context_of()
    log = context.log
    groups = [
        set(log.customer[log.item == item]) for item in range(log.shape[1])
    ]
    fast = _linked.similarities(context.liked, kind, None).toarray()
    for one, mine in enumerate(groups):
        for two, other in enumerate(groups):
            both = len(mine & other)
            slow = {
                "cosine": both / math.sqrt(len(mine) * len(other)),
                "jaccard": both / len(mine | other),
            }[kind]
            assert fast[one, two] == pytest.approx(
                0 if one == two else slow, rel=1e-5
            )


def test_only_the_strongest_neighbors_stay():
    context = _context_of(items=40)
    full = _linked.similarities(context.liked, "cosine", None).toarray()
    few = _linked.similarities(context.liked, "cosine", 5).toarray()
    assert ((few > 0).sum(axis=1) <= 5).all()
    for all_, kept in zip(full, few):
        np.testing.assert_allclose(
            np.sort(kept)[-5:], np.sort(all_)[-5:], rtol=1e-6
        )


def test_sar_matches_its_formula():
    context = _context_of()
    log = context.log
    method = _linked.Together("jaccard", 10.0, None)
    scores = context.fitted(method).scores(np.arange(log.shape[0]))
    links = _linked.similarities(context.liked, "jaccard", None).toarray()
    now = max(log.time)
    slow = np.zeros(log.shape)
    for customer, item, time in zip(log.customer, log.item, log.time):
        slow[customer] += 0.5 ** ((now - time) / 10) * links[item]
    np.testing.assert_allclose(scores.table.toarray(), slow, rtol=1e-4)


def test_ease_matches_numpy():
    context = _context_of()
    liked = context.liked.toarray().astype(float)
    inverse = np.linalg.inv(liked.T @ liked + 50 * np.eye(liked.shape[1]))
    weights = inverse / -np.diag(inverse)
    np.fill_diagonal(weights, 0)
    fitted = context.fitted(_ease.Ease(penalty=50.0))
    customers = np.array([4, 0, 9])
    rows, items = map(np.ravel, np.indices((3, liked.shape[1])))
    np.testing.assert_allclose(
        fitted.scores(customers).at(rows, items).reshape(3, -1),
        np.maximum(liked[customers] @ weights, 0),
        atol=1e-5,
    )


def test_ease_leaves_rare_items_out_when_there_are_too_many():
    context = _context_of(items=40)
    counts = context.liked.getnnz(axis=0)
    fitted = context.fitted(_ease.Ease(most=10))
    assert len(fitted.items) == 10
    assert counts[fitted.items].min() >= np.sort(counts)[-10]
    picks = fitted.scores(np.arange(5)).top(np.full(5, 40))
    assert set(picks.item) <= set(fitted.items)


@pytest.mark.parametrize("kind", ["product", "linked", "same"])
def test_best_lists_match_sorting(kind, monkeypatch):
    monkeypatch.setattr(_scores, "_CELLS", 50)
    rng = np.random.default_rng(3)
    left, right = rng.random((9, 4)), rng.random((4, 25)) - 0.4
    table = (left @ right).astype(np.float32)
    if kind == "product":
        scores = _scores.Product(left, right, np.arange(25), 25)
    elif kind == "linked":
        scores = _scores.Linked(sparse.csr_matrix(np.maximum(table, 0)))
    else:
        table = np.repeat(table[:1], 9, axis=0)
        scores = _scores.Same(table[0], 9)
    limits = np.array([0, 1, 2, 3, 4, 5, 6, 30, 2])
    picks = scores.top(limits)
    for row, limit in enumerate(limits):
        slow = [i for i in np.argsort(-table[row]) if table[row, i] > 0]
        assert list(picks.item[picks.row == row]) == slow[:limit]


@pytest.mark.parametrize("kind", ["full", "sparse"])
def test_of_equal_scores_the_first_items_win_on_every_computer(kind):
    rng = np.random.default_rng(4)
    table = rng.integers(0, 4, (60, 300)).astype(np.float32)
    limits = rng.integers(0, 200, 60)
    if kind == "full":
        # pylint: disable-next=protected-access
        picks = _scores._best(table, limits)
    else:
        # A product of sparse tables has no order within its rows.
        eye = sparse.eye_array(300, dtype=np.float32, format="csr")
        mixed = (sparse.csr_matrix(table[:, ::-1]) @ eye[::-1]).tocsr()
        picks = _scores.Linked(mixed).top(limits)
    for row, limit in enumerate(limits):
        slow = np.argsort(-table[row], kind="stable")[:limit]
        slow = slow[table[row, slow] > 0]
        np.testing.assert_array_equal(picks.item[picks.row == row], slow)


def test_customers_alike_match_a_slow_loop():
    context = _context_of(count=250, customers=40)
    sets = [{item for item, _ in one} for one in _histories(context.log)]
    slow = np.zeros(context.log.shape)
    clear = np.ones(len(sets), dtype=bool)
    for mine, chosen in enumerate(sets):
        closest = sorted(
            # Rounded, because 2 / sqrt(8) is not quite 1 / sqrt(2).
            (-round(len(chosen & one) / math.sqrt(len(one)), 9), other)
            for other, one in enumerate(sets)
            if other != mine and chosen & one
        )
        for close, other in closest[:7]:
            slow[mine, [*sets[other]]] -= close / math.sqrt(len(chosen))
        # Rounding decides between equal customers with sets of other sizes.
        edge = [len(sets[k]) for close, k in closest if close == closest[6][0]]
        clear[mine] = len(set(edge)) == 1
    fast = _full(context, _alike.Alike(most=7))
    assert clear.mean() > 0.6
    np.testing.assert_allclose(fast[clear], slow[clear], rtol=1e-4)
    everyone = _full(context, _alike.Alike(most=1_000))
    np.testing.assert_allclose(
        everyone[0],
        sum(
            len(sets[0] & one)
            / math.sqrt(len(sets[0]) * len(one))
            * np.isin(np.arange(20), [*one])
            for one in sets[1:]
            if one
        ),
        rtol=1e-4,
    )


def test_what_follows_matches_a_slow_loop():
    context = _context_of()
    log = context.log
    histories = _histories(log)
    links = np.zeros((log.shape[1], log.shape[1]))
    counts = np.zeros(log.shape[1])
    for history in histories:
        for place, (one, _) in enumerate(history):
            counts[one] += 1
            for step, (two, _) in enumerate(history[place + 1 : place + 4]):
                if two != one:
                    links[one, two] += 1 / (step + 1)
    links /= counts[:, None] + 5
    slow = np.zeros(log.shape)
    for customer, history in enumerate(histories):
        for back, (item, _) in enumerate(reversed(history)):
            slow[customer] += 0.5**back * links[item]
    fast = _full(context, _linked.Followed(window=3, fade=0.5))
    np.testing.assert_allclose(fast, slow, atol=2e-3)


def test_counting_methods_match_slow_loops():
    context = _context_of()
    log, now = context.log, context.log.time[-1]
    again, everyone = np.zeros(log.shape), [set() for _ in range(log.shape[1])]
    first = np.full(log.shape[1], np.inf)
    for customer, item, moment in zip(log.customer, log.item, log.time):
        again[customer, item] += 0.5 ** ((now - moment) / 10)
        everyone[item].add(customer)
        first[item] = min(first[item], moment)
    np.testing.assert_allclose(
        _full(context, _simple.Again(half_life=10)), again, atol=1e-4
    )
    popular = _full(context, _simple.Popular())
    assert (popular == [len(one) for one in everyone]).all()
    late = log.item[-20:]
    lately = _full(context, _simple.Popular(0.05))[0]
    assert set(np.flatnonzero(lately)) == set(late)
    newest = _full(context, _simple.Newest())[0]
    assert newest.argmax() == first.argmax()


def test_favorites_follow_the_share_of_past_choices():
    context = _context_of()
    log = context.log
    context.items = pd.DataFrame({"brand": np.arange(20) % 3})
    scores = _full(context, _simple.Favorites("brand"))
    for customer, history in enumerate(_histories(log)):
        chosen = {item for item, _ in history}
        if not chosen:
            assert not scores[customer].any()
            continue
        shares = [
            sum(item % 3 == brand for item in chosen) / len(chosen)
            for brand in range(3)
        ]
        top = scores[customer] / np.maximum(
            np.take(shares, np.arange(20) % 3), 1e-9
        )
        # Without the share, everyone sees the same popularity.
        rows = np.take(shares, np.arange(20) % 3) > 0
        offers = _full(context, _simple.Popular(0.05))[0]
        fresh = _full(context, _simple.Newest())[0]
        np.testing.assert_allclose(top[rows], (offers + fresh)[rows], rtol=1e-4)


@pytest.mark.parametrize("sampled", [False, True])
def test_chances_match_how_often_it_happens(sampled, monkeypatch):
    if sampled:
        monkeypatch.setattr(_chances, "_CUSTOMERS", 500)
        monkeypatch.setattr(_chances, "_QUIET", 10_000)
    rng = np.random.default_rng(2)
    count = 40_000
    table = pd.DataFrame(
        {
            "customer": rng.integers(0, 6_000, count),
            "item": np.minimum(rng.geometric(0.08, count), 60),
            "time": np.arange(count),
            "action": rng.choice(["view", "buy"], count, p=[0.8, 0.2]),
        }
    )
    log = _events.read(table, {})[0]
    before, after = _context.Context(log).earlier(0.1)
    customers = np.unique(after.customer)
    for code, name in enumerate(log.actions):
        steps = _steps.Steps(
            (("popular", _simple.Popular()),), (), _steps.Worth(((name, 1.0),))
        )
        happened = after.pairs(after.action == code)
        chance, hits = 0.0, 0.0
        for places, run in steps.runs(before, customers, 20):
            lists = run.lists
            chance += lists.score.sum()
            hits += _scores.look_up(
                happened[customers[places]], lists.row, lists.item
            ).sum()
        assert chance == pytest.approx(hits, rel=0.2)


@hypothesis.given(
    rows=hypothesis.strategies.lists(
        hypothesis.strategies.lists(
            hypothesis.strategies.integers(-3, 9), min_size=6, max_size=6
        ),
        min_size=1,
        max_size=8,
    ),
    limit=hypothesis.strategies.integers(0, 7),
)
@hypothesis.settings(max_examples=150, deadline=None)
def test_lists_never_break_their_promises(rows, limit):
    table = np.array(rows, dtype=np.float32)
    limits = np.full(len(rows), limit)
    linked = _scores.Linked(sparse.csr_matrix(np.maximum(table, 0)))
    product = _scores.Product(table, np.eye(6), np.arange(6), 6)
    for scores in (linked, product):
        picks = scores.top(limits)
        for row, values in enumerate(rows):
            mine = picks.score[picks.row == row]
            wanted = sorted((v for v in values if v > 0), reverse=True)
            assert list(mine) == wanted[:limit]
        assert (table[picks.row, picks.item] == picks.score).all()
        lengths = np.bincount(picks.row, minlength=len(rows))
        assert list(picks.place()) == [
            place for length in lengths for place in range(length)
        ]
