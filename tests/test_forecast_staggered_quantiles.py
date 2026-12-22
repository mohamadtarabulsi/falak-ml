# SPDX-License-Identifier: SUL-1.0
"""Check ranges for series that end on different dates."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

ensemble = pytest.importorskip("sklearn.ensemble")

_LEVELS = (0.1, 0.5, 0.9)
_DAY = pd.Timedelta(1, "D")


def _tree(level):
    return ensemble.GradientBoostingRegressor(
        loss="quantile", alpha=level, n_estimators=5, random_state=0
    )


def _models():
    return {
        "usual": forecast.baseline_quantiles("naive", quantiles=_LEVELS),
        "direct": forecast.quantile_regression(
            quantiles=_LEVELS, estimator_factory=_tree, strategy="stacked"
        ),
    }


def _data():
    """Makes four shops that stop on three different days."""
    rng = np.random.default_rng(3)
    parts = []
    for shop, first, last in [
        ("a", 0, 60),
        ("b", 0, 60),
        ("c", 0, 75),
        ("d", 35, 64),
    ]:
        dates = pd.date_range("2025-01-01", periods=last)[first:]
        values = 40 + rng.normal(size=len(dates)).cumsum()
        parts.append(
            pd.DataFrame({"unique_id": shop, "ds": dates, "y": values})
        )
    return pd.concat(parts, ignore_index=True)


def _fit(data, *, pool=True, plan=None, **options):
    plan = plan or forecast.Predictor(3, freq="D")
    return forecast.StaggeredPredictor(plan, pool=pool).fit_quantiles(
        data, _models(), quantiles=_LEVELS, windows=2, **options
    )


def _starts(rows):
    return rows.groupby("unique_id")["ds"].min().dt.tz_localize(None).to_dict()


def _first(data):
    return (data.groupby("unique_id")["ds"].max() + _DAY).to_dict()


def test_each_series_starts_after_its_own_last_date():
    data = _data()
    rows = _fit(data.sample(frac=1, random_state=1)).predict_quantiles()
    assert _starts(rows) == _first(data)
    assert (rows.groupby("unique_id").size() == 3 * len(_LEVELS)).all()


@pytest.mark.parametrize("pool", [True, False])
def test_matches_separate_searches(pool):
    data = _data()
    result = _fit(data, pool=pool)
    early = data.loc[data["ds"] < "2025-03-02"]
    # Shop d started late, so it has too few rows to help a and b.
    members = ["a", "b", "c"] if pool else ["a", "b"]
    alone = forecast.Predictor(3, freq="D").fit_quantiles(
        early.loc[early["unique_id"].isin(members)],
        _models(),
        quantiles=_LEVELS,
        windows=2,
    )
    expected = alone.predict_quantiles()
    rows = result.predict_quantiles()
    pd.testing.assert_frame_equal(
        rows.loc[rows["unique_id"].isin(["a", "b"])].reset_index(drop=True),
        expected.loc[expected["unique_id"].isin(["a", "b"])].reset_index(
            drop=True
        ),
    )
    sizes = result.leaderboard.groupby("issue_at")["n_targets"].first()
    assert sizes.tolist() == [2, 1, 1]


def test_later_values_of_other_series_change_nothing():
    data = _data()
    changed = data.copy()
    changed.loc[changed["ds"] > "2025-03-01", "y"] *= 100
    first, second = (_fit(rows).predict_quantiles() for rows in (data, changed))
    early = first["unique_id"].isin(["a", "b"])
    pd.testing.assert_frame_equal(first.loc[early], second.loc[early])
    assert not first.loc[~early].equals(second.loc[~early])


def _planned(data):
    """Adds a price that is known for three days after each last value."""
    ends = data.groupby("unique_id")["ds"].max()
    ahead = pd.DataFrame(
        [
            {"unique_id": shop, "ds": end + step * _DAY}
            for shop, end in ends.items()
            for step in (1, 2, 3)
        ]
    )
    rows = pd.concat([data, ahead], ignore_index=True)
    rows["price"] = 5 + rows["ds"].dt.dayofweek
    return rows.assign(known_at=pd.Timestamp("2024-12-01"))


def test_known_inputs_of_the_right_days_are_used():
    plan = forecast.Predictor(3, freq="D", known=("price",))
    rows = _planned(_data())
    result = _fit(rows, plan=plan)
    assert _starts(result.predict_quantiles()) == _first(_data())


def test_plans_published_late_do_not_help_earlier_series():
    plan = forecast.Predictor(3, freq="D", known=("price",))
    rows = _planned(_data())
    rows = rows.loc[rows["unique_id"].ne("d")]
    early = rows["unique_id"].ne("c")
    late = ~early & rows["ds"].between("2025-03-02", "2025-03-04")
    rows.loc[late, "known_at"] = pd.Timestamp("2025-03-02")
    first = _fit(rows, plan=plan).predict_quantiles()
    second = _fit(rows.loc[early], plan=plan).predict_quantiles()
    pd.testing.assert_frame_equal(
        first.loc[first["unique_id"].ne("c")].reset_index(drop=True), second
    )


def test_values_published_late_do_not_help_earlier_series():
    data = _data()
    data["available_at"] = data["ds"]
    late = data["unique_id"].eq("c") & data["ds"].eq("2025-02-20")
    data.loc[late, "available_at"] = pd.Timestamp("2025-03-05")
    first = _fit(data).predict_quantiles()
    second = _fit(data.loc[data["unique_id"] != "c"]).predict_quantiles()
    pd.testing.assert_frame_equal(
        first.loc[first["unique_id"] != "c"].reset_index(drop=True), second
    )


def test_newer_rows_give_new_forecasts(tmp_path):
    data = _data()
    result = _fit(data)
    path = tmp_path / "ranges"
    result.save(path)
    restored = forecast.StaggeredQuantiles.load(path, trusted=True)
    newer = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-03-02", periods=4),
            "y": 44.0,
        }
    )
    rows = pd.concat([data, newer], ignore_index=True)
    again = restored.predict_quantiles(rows, model="usual")
    assert _starts(again) == _first(rows)
    middle = again.loc[again["quantile"].eq(0.5)]
    last = rows.groupby("unique_id")["y"].last()
    np.testing.assert_allclose(
        middle.groupby("unique_id")["prediction"].first(), last
    )
    pd.testing.assert_frame_equal(
        restored.predict_quantiles(), result.predict_quantiles()
    )


def test_unknown_series_are_named():
    data = _data()
    result = _fit(data)
    extra = data.loc[data["unique_id"].eq("a")].assign(unique_id="new shop")
    with pytest.raises(ValueError, match="No search has seen new shop"):
        result.predict_quantiles(pd.concat([data, extra]))


def test_series_without_values_are_named():
    data = _data()
    data.loc[data["unique_id"].eq("b"), "y"] = np.nan
    with pytest.raises(ValueError, match="No values for b"):
        _fit(data)
