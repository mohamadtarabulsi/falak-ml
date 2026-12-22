# SPDX-License-Identifier: SUL-1.0
"""Custom out-of-sample metric contracts on saved predictor leaderboards."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


@pytest.fixture(scope="module", name="panel")
def _panel():
    pytest.importorskip("sklearn")
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=64),
            "y": np.sin(np.arange(64)) + np.arange(64) / 10,
        }
    )
    predictor = forecast.Predictor(3, horizon_weight=(0, 1, 3)).fit(
        data.iloc[:56], windows=3
    )
    return predictor, data.iloc[56:]


def test_replay_costs(panel):
    """Checks each score against the frozen forecasts on overlapping windows."""
    predictor, fresh = panel
    before = predictor.validation_predictions()

    def stock_cost(rows):
        assert set(rows.horizon) == {1, 2, 3}
        error = rows.actual - rows.prediction
        rows["prediction"] = 0
        return np.where(error > 0, error * 5, -error)

    report = forecast.predictor_leaderboard(
        predictor,
        fresh,
        step=1,
        extra_metrics={
            "stock": stock_cost,
            "enough": lambda rows: rows.prediction >= rows.actual,
        },
        sort_by="enough",
        ascending=False,
        extra_info=True,
    )
    assert report.test_enough.is_monotonic_decreasing
    for period, frame in (
        ("validation", before),
        ("test", forecast.replay_predictor(predictor, fresh, step=1)),
    ):
        for _, row in report.iterrows():
            group = frame.loc[frame.model == row.model]
            weights = np.take([0, 1, 3], group.horizon.to_numpy() - 1)
            delta = group.actual - group.prediction
            costs = 5 * delta.clip(lower=0) + (-delta).clip(lower=0)
            assert row[period + "_stock"] == pytest.approx(
                np.average(costs, weights=weights)
            )
            assert row[period + "_enough"] == pytest.approx(
                np.average(delta <= 0, weights=weights)
            )
    pd.testing.assert_frame_equal(before, predictor.validation_predictions())


def test_validation_subset(panel):
    """Reports just the named member and original weighted validation."""
    predictor, _ = panel
    board = forecast.predictor_leaderboard(
        predictor,
        models="ensemble",
        extra_metrics={"lead": lambda rows: rows.horizon},
        sort_by="lead",
    )
    assert board.model.tolist() == ["ensemble"]
    assert board.validation_lead.iat[0] == pytest.approx(2.75)
    assert "test_lead" not in board


@pytest.mark.parametrize(
    "kwargs",
    [
        {"extra_metrics": []},
        {"extra_metrics": {"mae": sum}},
        {"extra_metrics": {"a": "mae"}},
        {"extra_metrics": {"two words": sum}},
        {"extra_metrics": {"a": lambda _: 1}},
        {"extra_metrics": {"a": lambda x: list(x.model)}},
        {"extra_metrics": {"a": lambda x: x.horizon * np.inf}},
        {"extra_metrics": {"a": lambda x: x.horizon.iloc[::-1]}},
        {"ascending": False},
        {"sort_by": "mae", "ascending": 1},
    ],
)
def test_invalid_custom_metrics(panel, kwargs):
    """Rejects collisions, ambiguous sort order and invalid score vectors."""
    with pytest.raises(ValueError):
        forecast.predictor_leaderboard(panel[0], **kwargs)
