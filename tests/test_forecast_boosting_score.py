# SPDX-License-Identifier: SUL-1.0
"""Checks selection rules against errors calculated from issued forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import Ranking, rank
from falak_ml.forecast.boosting_cv import fit_boosted_cv
from falak_ml.forecast.regression import regression


def _series():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=80),
            "y": np.random.default_rng(0).normal(size=80),
        }
    )


def _run(data, engine="lightgbm", **kwargs):
    pytest.importorskip(engine)
    return fit_boosted_cv(
        data,
        engine,
        windows=3,
        horizon=4,
        rounds=6,
        learning_rate=0.4,
        model=regression(
            lags=(1,),
            windows=(),
            ewm=(),
            calendar=False,
            scale=False,
            strategy="recursive",
        ),
        **kwargs,
    )


def _errors(rows):
    point, y = rows["prediction"], rows["actual"]
    miss = np.sign(point - rows["reference"]) != np.sign(y - rows["reference"])
    return 200 * abs(point - y) / (abs(point) + abs(y)), miss


def test_minimizing_misses_changes_selected_round_and_refit():
    """One fewer direction miss outweighs an increase in MAE."""
    baseline = _run(_series())
    direction = _run(_series(), direction=True)
    assert baseline.best_iteration == 2
    assert direction.best_iteration == 3
    assert not np.allclose(
        baseline.predict()["prediction"], direction.predict()["prediction"]
    )
    np.testing.assert_allclose(
        baseline.history["validation_mae"], direction.history["validation_mae"]
    )
    _, wrong = _errors(direction.validation_predictions)
    assert wrong.sum() == 1
    assert direction.history["validation_miss_rate"].min() == pytest.approx(
        1 / 12
    )
    free = _run(_series(), direction_penalty=0)
    assert free.best_iteration == baseline.best_iteration
    np.testing.assert_allclose(
        free.history["validation_loss"], baseline.history["validation_mae"]
    )


def test_equal_misses_break_ties_by_value_then_earliest_round():
    data = _series()
    data["y"] = np.arange(len(data))
    run = _run(data, direction=True)
    assert run.history["validation_miss_rate"].nunique() == 1
    assert run.best_iteration == 6
    data.loc[67:, "y"] = 0
    flat = _run(data, metric="smape", direction=True)
    assert flat.history["validation_miss_rate"].eq(1).all()
    assert flat.history["validation_smape"].eq(200).all()
    assert flat.best_iteration == 1


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost"])
def test_proportional_direction_cost_with_delays_and_joint_weights(engine):
    data = _series()
    data["weight"] = np.arange(len(data)) % 5 + 1
    data["available_at"] = data["ds"] + pd.Timedelta(days=2)
    run = _run(
        data,
        engine,
        metric="smape",
        direction_penalty=25,
        horizon_weight=[0, 2, 1, 3],
        sample_weight="weight",
    )
    rows = run.validation_predictions
    assert rows["horizon"].tolist() == [2, 3, 4] * 3
    assert run.predict()["horizon"].tolist() == [1, 2, 3, 4]
    ref = rows["origin"] - pd.Timedelta(days=3)
    np.testing.assert_allclose(
        rows["reference"], data.set_index("ds").loc[ref, "y"]
    )
    losses = []
    for _, fold in rows.groupby("origin"):
        smape, wrong = _errors(fold)
        weights = fold["sample_weight"] * fold["horizon"].map(
            {2: 2, 3: 1, 4: 3}
        )
        losses.append(np.average(smape + 25 * wrong, weights=weights))
    selected = run.folds.loc[run.folds["iteration"] == run.best_iteration]
    np.testing.assert_allclose(selected["validation_loss"], losses)
    assert run.history["validation_loss"].min() == pytest.approx(
        np.mean(losses)
    )
    smape, wrong = _errors(rows)
    np.testing.assert_allclose(run.by_horizon["validation_smape"], smape)
    np.testing.assert_allclose(run.by_horizon["validation_miss_rate"], wrong)
    np.testing.assert_allclose(
        run.by_horizon["validation_loss"], smape + 25 * wrong
    )


def test_balanced_matches_rank_per_issue():
    policy = [2, 1, 0, 4]
    run = _run(_series(), metric="balanced", horizon_weight=policy)
    expected = [
        rank(fold, horizon_weight=policy)["loss"].iat[0]
        for _, fold in run.validation_predictions.groupby("origin")
    ]
    selected = run.folds.loc[run.folds["iteration"] == run.best_iteration]
    np.testing.assert_allclose(selected["validation_loss"], expected)
    assert run.history["validation_loss"].min() == pytest.approx(
        np.mean(expected)
    )


def test_sample_weighted_worst_horizon():
    first = _series().assign(unique_id="a", weight=4)
    second = first.assign(y=20 * first["y"], unique_id="b", weight=2)
    run = _run(
        pd.concat([first, second]),
        metric=Ranking(
            value=0, direction=0, bias=0, large_errors=0, worst_horizon=1
        ),
        sample_weight="weight",
        horizon_weight=[1, 2, 3, 4],
    )
    expected = []
    for _, issue in run.validation_predictions.groupby("origin"):
        scores = []
        for _, lead in issue.groupby("horizon"):
            smape, wrong = _errors(lead)
            scores.append(
                np.average(
                    (smape / 200 + wrong) / 2, weights=lead["sample_weight"]
                )
            )
        expected.append(max(scores))
    selected = run.folds.loc[run.folds["iteration"] == run.best_iteration]
    np.testing.assert_allclose(selected["validation_loss"], expected)


def test_extreme_horizon_weights_do_not_overflow_products():
    data = _series().assign(weight=4)
    ordinary = _run(data, horizon_weight=[1, 2, 1, 0], sample_weight="weight")
    large = _run(
        data, horizon_weight=[5e307, 1e308, 5e307, 0], sample_weight="weight"
    )
    pd.testing.assert_frame_equal(ordinary.history, large.history)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"metric": "other"}, "metric"),
        ({"metric": "balanced", "direction": True}, "already"),
        ({"direction_penalty": -1}, "direction_penalty"),
        ({"direction": True, "direction_penalty": 5}, "either"),
        ({"horizon_weight": [1, 2]}, "horizon_weight"),
        ({"horizon_weight": [0, 0, 0]}, "positive"),
    ],
)
def test_invalid_objectives(options, match):
    with pytest.raises(ValueError, match=match):
        fit_boosted_cv(_series(), horizon=3, windows=2, **options)


def test_no_intersection_between_positive_lead_and_sample_weights():
    data = _series().assign(weight=1)
    data.loc[79, "weight"] = 0
    with pytest.raises(ValueError, match="positive weight"):
        fit_boosted_cv(
            data,
            windows=1,
            horizon=2,
            horizon_weight=[0, 1],
            sample_weight="weight",
        )


def test_excluded_validation_label_does_not_select_rounds():
    """The last lead enters only the final refit, never selection."""
    data = _series()
    settings = {"horizon_weight": [1, 2, 1, 0], "metric": "balanced"}
    original = _run(data, **settings)
    data.loc[79, "y"] += 1_000
    changed = _run(data, **settings)
    assert changed.best_iteration == original.best_iteration
    assert changed.validation_predictions["ds"].max() == data.loc[78, "ds"]
    pd.testing.assert_frame_equal(original.history, changed.history)
    pd.testing.assert_frame_equal(original.by_horizon, changed.by_horizon)
