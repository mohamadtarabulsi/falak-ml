# SPDX-License-Identifier: SUL-1.0
"""Verify additive point forecasts and scenarios against known allocations."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_GROUPS = {"root": ["city", "c"], "city": ["a", "b"]}
_POINTS = {"a": 1.0, "b": 3.0, "city": 15.0, "c": 5.0, "root": 100.0}


@pytest.fixture(scope="module", name="result")
def _result():
    """Builds aligned forecasts with deliberately inconsistent base points."""
    dates = pd.date_range("2025-01-01", periods=20)
    data = pd.DataFrame({"ds": dates, "a": np.arange(1, len(dates) + 1)})
    data["b"] = 21 - data["a"]
    data["city"] = data["a"] + data["b"]
    data["c"] = 7
    data["root"] = data["city"] + data["c"]
    result = forecast.run(
        data.melt(id_vars="ds", var_name="unique_id", value_name="y"),
        {"last": forecast.seasonal(1)},
        horizon=2,
        windows=4,
        step=1,
        level=None,
        direction=True,
        ensemble=False,
        select=False,
    )
    for frame in (result.backtest, result.future):
        frame["prediction"] = frame["unique_id"].map(_POINTS)
    return result


def _wide(frame):
    """Returns matching scenarios indexed in chronological lead order."""
    keys = ["model", "origin", "horizon"]
    if "sample" in frame:
        keys.append("sample")
    return frame.pivot(index=keys, columns="unique_id", values="prediction")


@pytest.mark.parametrize(
    "anchors, expected",
    [
        (None, [18.75, 56.25, 25, 75, 100]),
        (["city", "c"], [3.75, 11.25, 5, 15, 20]),
        (["a", "b", "c"], [1, 3, 5, 4, 9]),
    ],
)
def test_anchor_levels(result, anchors, expected):
    """Fix the root, the middle level or the leaves and rescore all rows."""
    original = result.future.copy()
    shuffled = dataclasses.replace(
        result,
        backtest=result.backtest.sample(frac=1.0, random_state=8),
        future=result.future.assign(selected_model="last"),
    )
    adjusted = forecast.allocate(
        shuffled, _GROUPS, anchors=anchors, level=0.5, calibration_window=2
    )
    for frame in (adjusted.backtest, adjusted.future):
        table = _wide(frame)
        np.testing.assert_allclose(table, np.tile(expected, (len(table), 1)))
        assert "selected_model" not in frame
    assert "direction_accuracy" in adjusted.leaderboard
    errors = (
        adjusted.backtest["actual"] - adjusted.backtest["prediction"]
    ).abs()
    assert adjusted.leaderboard["mae"].item() == pytest.approx(errors.mean())
    assert (adjusted.future["n_calibration"] == 2).all()
    assert adjusted.future["lower"].notna().all()
    pd.testing.assert_frame_equal(original, result.future)


def test_history_cutoffs_and_overlapping_dates(result):
    """Every date counts once, after all siblings have been released."""
    past = result.backtest.copy()
    dates = sorted(past["ds"].unique())
    delayed = (past["unique_id"] == "a") & (past["ds"] == dates[0])
    past.loc[delayed, "available_at"] = dates[2]
    adjusted = forecast.allocate(
        dataclasses.replace(result, backtest=past),
        _GROUPS,
        method="history",
        level=None,
    )
    table = _wide(adjusted.backtest)
    # Day 1 has no released history. Day 2 has a released city total but
    # no complete (a, b) pair. Day 3 sees only Day 2, since equality excludes
    # Day 1. Day 4 can use Days 1, 2, 3 once each despite overlapping leads.
    np.testing.assert_allclose(table["city"], np.repeat([50, 75, 75, 75], 2))
    np.testing.assert_allclose(
        table["a"], np.repeat([25, 37.5, 75 * 17 / 21, 75 * 17 / 21], 2)
    )
    np.testing.assert_allclose(_wide(adjusted.future)["a"], 75 * 18 / 21)
    assert "lower" not in adjusted.future


def test_unpublished_sizes_do_not_change_allocations(result):
    """A delayed sibling hides its entire date even for live forecasts."""
    past = result.backtest.copy()
    last = past["ds"] == past["ds"].max()
    past.loc[last & (past["unique_id"] == "b"), "available_at"] = result.future[
        "origin"
    ].min()
    adjusted = forecast.allocate(
        dataclasses.replace(result, backtest=past), _GROUPS, method="history"
    )
    past.loc[last & (past["unique_id"] == "a"), "actual"] = 0.0
    past.loc[last & (past["unique_id"] == "b"), "actual"] = 21.0
    changed = forecast.allocate(
        dataclasses.replace(result, backtest=past), _GROUPS, method="history"
    )
    for first, second in [
        (adjusted.future, changed.future),
        (adjusted.backtest, changed.backtest),
    ]:
        pd.testing.assert_frame_equal(_wide(first), _wide(second))
    np.testing.assert_allclose(_wide(changed.future)["a"], 75 * 17.5 / 21)


def test_nonpositive_weights_and_signed_anchor(result):
    """Negative weights get zero share, with equal splits at zero mass."""
    frame = result.future.copy()
    points = {"a": 0.0, "b": -3.0, "city": 10.0, "c": -5.0, "root": -20.0}
    first = frame["horizon"] == 1
    frame.loc[first, "prediction"] = frame.loc[first, "unique_id"].map(points)
    adjusted = forecast.allocate(
        dataclasses.replace(result, future=frame), _GROUPS
    )
    np.testing.assert_allclose(
        _wide(adjusted.future),
        [[-10, -10, 0, -20, -20], [18.75, 56.25, 25, 75, 100]],
    )


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"anchors": "city"}, "anchor IDs"),
        ({"anchors": []}, "anchor IDs"),
        ({"anchors": ["c", "c"]}, "anchor IDs"),
        ({"anchors": ["missing"]}, "anchor IDs"),
        ({"anchors": ["city", "a", "c"]}, "overlap"),
        ({"anchors": ["root", "a"]}, "overlap"),
        ({"anchors": ["city"]}, "cover leaf"),
        ({"method": "ols"}, "forecast or history"),
    ],
)
def test_invalid_settings(result, settings, message):
    """Require one preserved forecast along each path through the tree."""
    with pytest.raises(ValueError, match=message):
        forecast.allocate(result, _GROUPS, **settings)


@pytest.mark.parametrize(
    "groups",
    [
        {"root": ["city", "c"]},
        {"root": ["a", "b"], "city": ["b", "c"]},
    ],
)
def test_reject_forest_and_shared_members(result, groups):
    """Disallow ambiguity between independent hierarchies or shared leaves."""
    with pytest.raises(ValueError, match="one tree"):
        forecast.allocate(result, groups)


@pytest.mark.parametrize("field", ["actual", "reference"])
def test_inconsistent_observations(result, field):
    """Stored actuals and direction references must match known totals."""
    past = result.backtest.copy()
    past.loc[past["unique_id"] == "city", field] += 1.0
    with pytest.raises(ValueError, match=f"Incoherent {field}"):
        forecast.allocate(dataclasses.replace(result, backtest=past), _GROUPS)


def test_overflow_in_middle_out_sum(result):
    """Detect totals that cannot be represented as finite doubles."""
    future = result.future.copy()
    future["prediction"] = np.finfo(float).max
    with pytest.raises(ValueError, match="numeric scale"):
        forecast.allocate(
            dataclasses.replace(result, future=future),
            _GROUPS,
            anchors=["city", "c"],
        )


def test_joint_paths(result):
    """Ensure each draw and lead remains coherent after a root adjustment."""
    samples = forecast.paths(result, model="last", num_samples=8)
    samples = samples.sample(frac=1.0, random_state=3).reset_index(drop=True)
    samples.loc[samples["unique_id"] == "root", "prediction"] *= 2
    original = samples.copy()
    adjusted = forecast.allocate_samples(samples, _GROUPS)
    table = _wide(adjusted)
    expected = _wide(samples)
    expected[["a", "b", "city", "c"]] *= 2
    np.testing.assert_allclose(table, expected)
    pd.testing.assert_frame_equal(original, samples)
    pd.testing.assert_frame_equal(
        original.drop(columns="prediction"),
        adjusted.drop(columns="prediction"),
    )


def test_middle_out_distribution_scoring(result):
    """Handle different sample counts and preserve historical scoring data."""
    rows = result.backtest
    draws = pd.concat(
        [
            rows.assign(sample=0),
            rows.assign(sample=1, prediction=rows["prediction"] * 2),
            rows.assign(sample=0, model="other"),
        ]
    )
    adjusted = forecast.allocate_samples(draws, _GROUPS, anchors=["city", "c"])
    table = _wide(adjusted)
    np.testing.assert_allclose(table["root"], table["city"] + table["c"])
    np.testing.assert_allclose(table["city"], table["a"] + table["b"])
    np.testing.assert_allclose(table["city"], _wide(draws)["city"])
    scores = forecast.distribution_scores(adjusted)
    assert (scores["n"] == len(rows)).all()
    assert np.isfinite(scores["crps"]).all()


def test_invalid_samples(result):
    """Reject marginal quantiles, mismatched labels and invalid sources."""
    draws = forecast.paths(result, model="last", num_samples=5)
    with pytest.raises(ValueError, match="joint samples"):
        forecast.allocate_samples(
            draws.rename(columns={"sample": "quantile"}).assign(
                quantile=lambda frame: (frame["quantile"] + 1) / 6
            ),
            _GROUPS,
        )
    with pytest.raises(ValueError, match="actual and available_at"):
        forecast.allocate_samples(draws.assign(actual=1), _GROUPS)
    with pytest.raises(ValueError, match="distribution"):
        forecast.allocate_samples(draws.iloc[1:], _GROUPS)
    with pytest.raises(ValueError, match="finite"):
        forecast.allocate_samples(draws.assign(prediction=np.inf), _GROUPS)
    with pytest.raises(ValueError, match="source_origin"):
        forecast.allocate_samples(
            draws.assign(source_origin=draws["origin"]), _GROUPS
        )
    draws.loc[0, "source_origin"] = pd.Timestamp("2024-12-31")
    with pytest.raises(ValueError, match="source_origin"):
        forecast.allocate_samples(draws, _GROUPS)
