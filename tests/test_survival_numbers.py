# SPDX-License-Identifier: SUL-1.0
"""Checks survival estimates and scores against loops and lifelines."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.survival import _cox
from falak_ml.survival import _curves
from falak_ml.survival import _hazards
from falak_ml.survival import _newton
from falak_ml.survival import _parametric
from falak_ml.survival import _periods
from falak_ml.survival import _ranks
from falak_ml.survival import _scores


def _rows(count=300, whole=False, late=False, seed=0):
    """Draws inputs with rows of entry, duration and event."""
    rng = np.random.default_rng(seed)
    inputs = rng.normal(size=(count, 3))
    effects = np.array([0.8, -0.5, 0.3])
    ends = 10 * rng.weibull(1.5, count) * np.exp(-inputs @ effects / 1.5)
    seen = rng.uniform(0, 20, count)
    if whole:
        ends, seen = np.ceil(ends), np.ceil(seen)
    entry = np.full(count, -1.0)
    if late:
        entry = rng.uniform(-3, 8, count)
        entry = np.where(entry < 0, -1.0, np.floor(entry) if whole else entry)
    lasted = np.minimum(ends, seen)
    rows = np.column_stack([entry, lasted, ends <= seen])
    kept = entry < lasted
    return inputs[kept], rows[kept]


CASES = [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.parametrize("whole, late", CASES)
def test_kaplan_meier_matches_a_loop(whole, late):
    _, rows = _rows(whole=whole, late=late)
    times = np.array([0.5, 2, 5, 9.5, 14])
    expected = []
    for time in times:
        share = 1.0
        for moment in np.unique(rows[(rows[:, 2] > 0), 1]):
            if moment <= time:
                watched = (rows[:, 0] < moment) & (rows[:, 1] >= moment)
                happened = (rows[:, 1] == moment) & (rows[:, 2] > 0)
                share *= 1 - happened.sum() / watched.sum()
        expected.append(share)
    found = _curves.kaplan_meier(rows, times)
    np.testing.assert_allclose(found, expected, rtol=1e-12)


@pytest.mark.parametrize("whole, late", CASES)
def test_cox_likelihood_matches_efron_by_hand(whole, late):
    inputs, rows = _rows(120, whole, late)
    effects = np.array([0.4, -0.2, 0.1])
    risk = np.exp(inputs @ effects)
    expected = 0.0
    for moment in np.unique(rows[rows[:, 2] > 0, 1]):
        watched = (rows[:, 0] < moment) & (rows[:, 1] >= moment)
        tied = (rows[:, 1] == moment) & (rows[:, 2] > 0)
        expected += np.log(risk[tied]).sum()
        for place in range(tied.sum()):
            share = place / tied.sum()
            left = risk[watched].sum() - share * risk[tied].sum()
            expected -= np.log(left)
    likelihood = _cox.PartialLikelihood(inputs, rows)
    assert likelihood(effects)[0] == pytest.approx(expected, rel=1e-10)


def _slopes(function, at, width=1e-5):
    """Differentiates a function by small steps in each direction."""
    steps = width * np.eye(len(at))
    return np.array(
        [(function(at + s) - function(at - s)) / 2 / width for s in steps]
    )


@pytest.mark.parametrize("name", ["cox", *_parametric.SHAPES])
@pytest.mark.parametrize("whole, late", CASES)
def test_likelihoods_have_the_right_slope_and_curvature(name, whole, late):
    inputs, rows = _rows(120, whole, late)
    at = np.array([0.4, -0.2, 0.1])
    if name == "cox":
        likelihood = _cox.PartialLikelihood(inputs, rows)
    else:
        shape = _parametric.SHAPES[name]
        likelihood = _parametric.Likelihood(inputs, rows, shape)
        at = np.array([1.2, 2.5, *at])
    _, slope, curvature = likelihood(at)
    np.testing.assert_allclose(
        slope, _slopes(lambda x: likelihood(x)[0], at), atol=1e-4, rtol=1e-5
    )
    np.testing.assert_allclose(
        curvature,
        -_slopes(lambda x: likelihood(x)[1], at),
        atol=1e-4,
        rtol=1e-5,
    )


def test_cox_recovers_planted_effects():
    inputs, rows = _rows(20_000)
    found, _, _ = _newton.climb(
        _cox.PartialLikelihood(inputs, rows), np.zeros(3), np.zeros(3)
    )
    np.testing.assert_allclose(found, [0.8, -0.5, 0.3], atol=0.04)


@pytest.mark.parametrize("whole, late", CASES)
def test_cox_matches_lifelines(whole, late):
    lifelines = pytest.importorskip("lifelines")
    inputs, rows = _rows(500, whole, late)
    found, height, _ = _newton.climb(
        _cox.PartialLikelihood(inputs, rows), np.zeros(3), np.zeros(3)
    )
    table = pd.DataFrame(inputs, columns=list("abc")).assign(
        ends=rows[:, 1], event=rows[:, 2], entry=np.maximum(rows[:, 0], 0)
    )
    other = lifelines.CoxPHFitter().fit(
        table,
        "ends",
        "event",
        entry_col="entry",
        fit_options={"precision": 1e-10},
    )
    np.testing.assert_allclose(found, other.params_, atol=1e-5)
    assert height == pytest.approx(other.log_likelihood_, abs=1e-6)


@pytest.mark.parametrize("whole, late", CASES)
def test_concordance_matches_all_pairs(whole, late):
    inputs, rows = _rows(150, whole, late)
    risk = np.round(inputs[:, 0], 1)
    entry, ends, event = rows.T
    top = bottom = 0.0
    for one in np.flatnonzero((event > 0) & (ends <= 12)):
        weight = _curves.still_watched(rows, ends[[one]], before=True)[0] ** -2
        for other in range(len(rows)):
            outlasts = ends[other] > ends[one] or (
                ends[other] == ends[one] and not event[other]
            )
            if outlasts and entry[other] < ends[one]:
                bottom += weight
                top += weight * (
                    (risk[one] > risk[other]) + (risk[one] == risk[other]) / 2
                )
    found = _ranks.concordance(rows, risk, 12.0)
    assert found == pytest.approx(top / bottom, rel=1e-10)


def test_brier_score_without_censoring_is_the_squared_error():
    rng = np.random.default_rng(0)
    ends = rng.exponential(5, 200)
    rows = np.column_stack([np.full(200, -1.0), ends, np.ones(200)])
    times = np.array([1.0, 3.0, 6.0])
    curves = np.sort(rng.uniform(size=(200, 3)))[:, ::-1]
    expected = ((ends[:, None] > times) - curves) ** 2
    found = _scores.brier(rows, times, curves)
    np.testing.assert_allclose(found, expected.mean(axis=0), rtol=1e-12)


def test_brier_score_makes_up_for_rows_no_longer_watched():
    rng = np.random.default_rng(1)
    ends, seen = rng.exponential(5, 40_000), rng.uniform(0, 12, 40_000)
    never = np.full(len(ends), -1.0)
    full = np.column_stack([never, ends, np.ones(len(ends))])
    cut = np.column_stack([never, np.minimum(ends, seen), ends <= seen])
    times = np.array([2.0, 5.0, 8.0])
    curves = np.tile([0.9, 0.5, 0.1], (len(ends), 1))
    found = _scores.brier(cut, times, curves)
    np.testing.assert_allclose(
        found, _scores.brier(full, times, curves), atol=0.01
    )


@pytest.mark.parametrize("late", [False, True])
def test_periods_give_back_the_kaplan_meier_curve(late):
    _, rows = _rows(whole=True, late=late)
    periods = _periods.Periods(rows, 1000)
    pairs = periods.expand(rows)
    size = len(periods.ends)
    events = np.bincount(pairs.period, pairs.happened, size)
    chances = events / np.bincount(pairs.period, pairs.share, size)
    times = np.array([1.0, 4, 8, 12])
    found = periods.survival(chances[None], times)[0]
    np.testing.assert_allclose(
        found, _curves.kaplan_meier(rows, times), rtol=1e-9
    )


class _Shares:
    """Predicts the weighted share of events in each period."""

    def fit(self, inputs, answers, sample_weight):
        events = pd.Series(answers * sample_weight).groupby(inputs["(period)"])
        weights = pd.Series(sample_weight).groupby(inputs["(period)"])
        self.shares_ = events.sum() / weights.sum()
        return self

    def predict_proba(self, inputs):
        chance = inputs["(period)"].map(self.shares_).to_numpy()
        return np.column_stack([1 - chance, chance])

    def get_params(self, deep=True):
        del deep
        return {}


def test_sampled_lines_keep_the_chances(monkeypatch):
    inputs, rows = _rows(3000)
    monkeypatch.setattr(_hazards, "_LINES", 9000)
    model = _hazards.DiscreteTime(_Shares()).fit(pd.DataFrame(inputs), rows)
    times = np.array([2.0, 6.0, 12.0])
    found = model.predict_survival(pd.DataFrame(inputs[:1]), times)[0]
    np.testing.assert_allclose(
        found, _curves.kaplan_meier(rows, times), atol=0.03
    )
