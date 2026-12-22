# SPDX-License-Identifier: SUL-1.0
"""Tests groups of series and customers built from dated rows."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import metrics

from falak_ml import forecast
from falak_ml import groups
from falak_ml.forecast.dtw import dtw_distance
from falak_ml.groups import _purchases
from falak_ml.groups import _series
from falak_ml.groups import _shapes


def _shops(count=80, days=140, seed=0, noise=0.2):
    """Returns shops that peak on weekends or midweek, of any size."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days)
    weekend = np.isin(dates.day_of_week, [5, 6])
    kind = np.arange(count) % 2
    parts = []
    for shop, late in enumerate(kind):
        level = 1 + 0.8 * np.where(weekend, late, 1 - late)
        size = 10 ** rng.uniform(0, 4)
        sales = size * (level + rng.normal(0, noise, days))
        parts.append(
            pd.DataFrame({"unique_id": f"s{shop}", "ds": dates, "y": sales})
        )
    frame = pd.concat(parts, ignore_index=True)
    return frame.sample(frac=1, random_state=0), kind


def _kinds(finder, kind):
    """Returns the planted kind of each item in the finder's order."""
    return [kind[int(item[1:])] for item in finder.members()["item"]]


@pytest.mark.parametrize("model", ["k_means", "correlation"])
def test_series_group_by_shape_and_not_by_size(model):
    frame, kind = _shops()
    finder = groups.GroupFinder().fit(frame, [model])
    found = finder.members()["group"]
    assert metrics.adjusted_rand_score(_kinds(finder, kind), found) > 0.95
    assert "2 groups in 80 series" in finder.report()
    assert "day" in " ".join(finder.describe())


def test_before_hides_later_rows():
    frame, _ = _shops()
    late = frame["ds"] >= "2024-04-01"
    changed = frame.assign(y=frame["y"].where(~late, -5.0))
    results = [
        groups.GroupFinder().fit(data, ["k_means"], before="2024-04-01")
        for data in (frame, changed, frame[~late])
    ]
    for other in results[1:]:
        pd.testing.assert_frame_equal(results[0].map(), other.map())


def test_warped_matches_the_exact_distance():
    rng = np.random.default_rng(0)
    left, right = rng.normal(size=(2, 6, 25))
    fast = _shapes.warped(left, right, 4)
    exact = [
        dtw_distance(one, other, window=4, cost="squared_euclidean")
        for one, other in zip(left, right)
    ]
    np.testing.assert_allclose(fast, exact)


def test_dtw_forgives_small_shifts():
    rng = np.random.default_rng(0)
    dates, parts = pd.date_range("2024-01-01", periods=60), []
    for item in range(60):
        center = [15, 42][item % 2] + rng.integers(-3, 4)
        curve = np.exp(-(((np.arange(60) - center) / 3) ** 2))
        curve += rng.normal(0, 0.05, 60)
        parts.append(
            pd.DataFrame({"unique_id": f"s{item}", "ds": dates, "y": curve})
        )
    finder = groups.GroupFinder(groups=2)
    finder.fit(pd.concat(parts), ["dtw"])
    found = finder.members()["group"]
    truth = _kinds(finder, np.arange(60) % 2)
    assert metrics.adjusted_rand_score(truth, found) == 1


def test_purchases_become_habits_by_hand():
    rows = pd.DataFrame(
        {
            "item": ["a", "a", "a", "a", "b"],
            "time": pd.to_datetime(
                ["2024-01-01", "2024-01-01", "2024-01-11", "2024-01-31"]
                + ["2024-02-05"]
            ),
            "value": [10.0, 20.0, 30.0, 60.0, 7.0],
        }
    )
    table = _purchases.describe(rows, pd.Timestamp("2024-02-10"))
    assert table.loc["a"].tolist() == [
        10,
        40,
        3,
        40,
        15,
        pytest.approx(np.sqrt(50) / 15),
        120,
    ]
    assert table.loc["b"].iloc[:4].tolist() == [5, 5, 1, 7]
    assert table.loc["b"].iloc[4:6].isna().all()


def test_customers_group_by_how_they_buy():
    rng = np.random.default_rng(0)
    parts = []
    for customer in range(120):
        often = customer % 3 == 0
        gaps = rng.exponential(6 if often else 45, 60 if often else 8) + 1
        dates = pd.Timestamp("2024-12-31") - pd.to_timedelta(
            np.cumsum(gaps).round(), unit="D"
        )
        amount = rng.lognormal(2 if often else 4.5, 0.2, len(gaps))
        parts.append(
            pd.DataFrame(
                {"customer": f"c{customer}", "date": dates, "amount": amount}
            )
        )
    finder = groups.GroupFinder().fit(pd.concat(parts), ["k_means"])
    found = finder.members()["group"]
    truth = _kinds(finder, np.arange(120) % 3 == 0)
    assert metrics.adjusted_rand_score(truth, found) > 0.95
    text = " ".join(finder.describe())
    assert "of customers" in text and "buys often" in text


def test_two_rows_on_one_date_are_refused():
    frame, _ = _shops(4, 20)
    twice = pd.concat([frame, frame.head(1)])
    with pytest.raises(ValueError, match="two rows on one date"):
        groups.GroupFinder(kind="series").fit(twice)


def _buyers(count=60, seed=0):
    """Returns the purchases of regular and rare customers in one year."""
    rng = np.random.default_rng(seed)
    parts = []
    for customer in range(count):
        often = customer % 2
        gaps = rng.exponential(5 if often else 40, 50 if often else 7) + 1
        dates = pd.Timestamp("2024-12-31") - pd.to_timedelta(
            np.cumsum(gaps).round(), unit="D"
        )
        parts.append(
            pd.DataFrame(
                {
                    "customer": f"c{customer}",
                    "date": dates,
                    "amount": rng.lognormal(3, 0.2, len(gaps)),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_one_customer_gets_the_same_group_as_among_all():
    frame = _buyers()
    finder = groups.GroupFinder(groups=2).fit(frame, ["k_means"])
    every = finder.predict(frame)
    for name in ["c0", "c1", "c2", "c3"]:
        alone = finder.predict(frame[frame["customer"] == name])
        assert alone.to_dict() == {name: every[name]}


def test_growth_alone_forms_groups():
    rng = np.random.default_rng(0)
    dates, parts = pd.date_range("2024-01-01", periods=200), []
    for item in range(90):
        line = 1 + [-0.6, 0.0, 0.8][item % 3] * np.linspace(-0.5, 0.5, 200)
        sales = rng.uniform(5, 500) * (line + rng.normal(0, 0.3, 200))
        parts.append(
            pd.DataFrame({"unique_id": f"s{item}", "ds": dates, "y": sales})
        )
    finder = groups.GroupFinder().fit(pd.concat(parts))
    truth = _kinds(finder, np.arange(90) % 3)
    found = finder.members()["group"]
    assert metrics.adjusted_rand_score(truth, found) > 0.95
    assert "Left out: Monday, Tuesday, Wednesday, 7 more" in finder.report()
    assert "grows more" in " ".join(finder.describe())


def test_traits_by_hand():
    dates = pd.date_range("2024-01-01", periods=28)
    weekly = np.tile([1, 1, 1, 1, 1, 1, 8], 4)
    rising = np.arange(1, 29)
    rows = pd.DataFrame(
        {
            "item": np.repeat(["weekly", "rising"], 28),
            "time": [*dates, *dates],
            "value": np.r_[weekly * 30.0, rising * 1.0],
        }
    )
    table, shapes, apart = _series.describe(rows)
    assert shapes == {"Monday to Sunday": _series.DAYS}
    assert table.loc["rising", "growth"] == pytest.approx(27 / 14.5)
    assert table.loc["rising", _series.DAYS].abs().max() < 1e-9
    assert table.loc["weekly", "average"] == pytest.approx(60)
    assert table.loc["weekly", "Sunday"] == pytest.approx(3, abs=0.1)
    assert "average" in apart


def test_flags_help_a_forecast_of_later_dates():
    frame, _ = _shops(40, 84, noise=0.5)
    truth, _ = _shops(40, 84, noise=0)
    first = pd.Timestamp("2024-03-18")
    finder = groups.GroupFinder().fit(frame, ["k_means"], before=first)
    known = finder.add_to(frame[frame["ds"] < first], flags=True)
    later = truth[truth["ds"].between(first, first + pd.Timedelta(6, "D"))]
    trees = ensemble.HistGradientBoostingRegressor(max_iter=40, random_state=0)
    recipe = forecast.regression(trees, lags=(1, 2))
    errors = []
    for static in ([], ["group 2"]):
        predictor = forecast.Predictor(horizon=7, freq="D", static=static)
        predictor.fit_single(known, recipe)
        errors.append(predictor.evaluate(later)["wape"].iloc[0])
    assert errors[1] < 0.75 * errors[0]


def test_no_known_item_is_an_error():
    frame, _ = _shops(24, 40)
    finder = groups.GroupFinder(groups=2).fit(frame, ["k_means"])
    with pytest.raises(ValueError, match="was seen in fit"):
        finder.add_to(frame.assign(unique_id="else"))
