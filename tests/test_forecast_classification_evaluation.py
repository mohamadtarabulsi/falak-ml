# SPDX-License-Identifier: SUL-1.0
"""Tests released multiclass forecasts and asymmetric action costs."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from falak_ml import forecast
from falak_ml.forecast import classification_metrics as metrics
from falak_ml.forecast.classification_evaluation import (
    class_decisions,
    evaluate_classification,
)


def _history():
    dates = pd.date_range("2026-01-01", periods=4)
    return pd.DataFrame(
        {
            "unique_id": "store",
            "ds": dates,
            "origin": dates[0],
            "horizon": [1, 2, 3, 4],
            "available_at": dates + pd.Timedelta(hours=1),
            "model": "prior",
            "prediction": ["north", "north", "south", "north"],
            "prob_north": [0.8, 0.5, 0, 1],
            "prob_south": [0.2, 0.5, 1, 0],
            "prob_idle": 0,
            "actual": ["north", "south", "south", "north"],
        }
    )


def _costs():
    return pd.DataFrame(
        {"north": [3, 0, 6], "south": [3, 1, 0], "inspect": 0.7},
        index=["idle", "north", "south"],
    )


def _labels(frame):
    return frame[["unique_id", "ds", "actual", "available_at"]].rename(
        columns={"actual": "y"}
    )


def _live(frame):
    return frame.drop(columns=["actual", "available_at"])


def test_release_aware_reports_and_hand_calculated_calibration():
    result = evaluate_classification(_history(), as_of="2026-01-05", bins=2)
    assert result.decisions is None
    score = result.scores.iloc[0]
    assert score.n == 4
    assert score.accuracy == 0.75
    assert score.brier == pytest.approx(0.145)
    assert score.log_loss == pytest.approx(-np.log(0.4) / 4)
    assert score.macro_ece == pytest.approx(0.25 / 3)
    summary = result.classes.set_index("label")
    assert summary.brier.sum() == pytest.approx(score.brier)
    assert summary.loc["north", "precision"] == pytest.approx(2 / 3)
    assert summary.loc["north", "ece"] == pytest.approx(0.075)
    assert summary.loc["south", "ece"] == pytest.approx(0.175)
    assert summary.loc["idle", "support"] == 0
    assert pd.isna(summary.loc["idle", "recall"])
    matrix = result.confusion.pivot(
        index="actual", columns="prediction", values="n"
    )
    assert len(result.confusion) == 9
    assert matrix.loc["south", "north"] == 1
    assert matrix.loc["north", "south"] == 0
    assert matrix.loc["idle"].sum() == 0
    table = result.reliability.set_index(["label", "bin"])
    assert len(table) == 5
    row = table.loc[("north", 1)]
    assert (row.left, row.right, row.n) == (0.5, 1, 3)
    assert row.mean_probability == pytest.approx(2.3 / 3)
    assert row.observed_rate == pytest.approx(2 / 3)
    assert row.absolute_gap == pytest.approx(0.1)


def test_cost_minimization_uses_class_names_and_separate_action_names():
    source = _history()
    source.index = [4, 4, 0, -1]
    live = _live(source)
    actions = class_decisions(live, _costs())
    assert actions.action.tolist() == ["inspect", "south", "south", "north"]
    assert actions.expected_cost.tolist() == pytest.approx([0.7, 0.5, 0, 0])
    pd.testing.assert_frame_equal(actions[live.columns], live)
    pd.testing.assert_frame_equal(
        actions, class_decisions(live, _costs().iloc[::-1])
    )
    assert "realized_cost" not in actions
    report = evaluate_classification(source, costs=_costs(), as_of="2026-01-05")
    assert report.decisions.realized_cost.tolist() == [0.7, 0, 0, 0]
    assert report.scores.mean_realized_cost.item() == pytest.approx(0.7 / 4)
    assert report.scores.mean_expected_cost.item() == pytest.approx(0.3)
    assert report.scores.accuracy.item() == 0.75


def test_new_labels_join_multiple_models_and_overlapping_windows():
    data = pd.DataFrame(
        {
            "unique_id": "001",
            "ds": pd.date_range("2025-01-01", periods=52),
            "y": np.resize([20, 10, 10], 52),
        }
    )
    run = forecast.run_classification(
        data,
        models={
            "constant": DummyClassifier(strategy="most_frequent"),
            "prior": DummyClassifier(strategy="prior"),
        },
        classes=(10, 20, 30),
        horizon=3,
        windows=4,
        step=1,
    )
    history = run.backtest.sample(frac=1, random_state=5)
    labels = _labels(history).drop_duplicates()
    assert len(labels) == 6
    assert (
        labels.available_at
        == labels.ds + pd.Timedelta(days=1) - pd.Timedelta(1, "ns")
    ).all()
    options = dict(
        costs=pd.DataFrame(
            np.ones((3, 3)) - np.eye(3),
            index=[30, 20, 10],
            columns=[30, 20, 10],
        ),
        by=("horizon", "unique_id"),
        as_of=labels.available_at.max(),
    )
    report = evaluate_classification(_live(history), labels=labels, **options)
    embedded = evaluate_classification(history, **options)
    pd.testing.assert_frame_equal(report.scores, embedded.scores)
    assert report.scores.n.sum() == 22
    for row in report.scores.itertuples():
        sample = report.decisions[
            (report.decisions.model == row.model)
            & (report.decisions.horizon == row.horizon)
        ]
        assert row.mean_realized_cost == pytest.approx(
            (sample.action != sample.actual).mean()
        )
        assert row.mean_expected_cost == pytest.approx(
            1 - sample.filter(regex="^prob_").max(axis=1).mean()
        )
    actions = class_decisions(run.future, options["costs"])
    assert set(actions.action) == {10}


def test_late_labels_never_enter_scores_or_decisions():
    frame = _history()
    frame.loc[0, "available_at"] = frame.available_at.iloc[-1]
    frame.loc[[0, 3], "actual"] = ["invalid", None]
    cutoff = frame.available_at.iloc[-1]
    backtest = evaluate_classification(frame, as_of=cutoff, costs=_costs())
    labels = _labels(frame).iloc[:-1].copy()
    labels["y"] = ["arbitrary", "south", "south"]
    other = evaluate_classification(
        _live(frame), as_of=cutoff, labels=labels, costs=_costs()
    )
    assert other.decisions.horizon.tolist() == [2, 3]
    pd.testing.assert_frame_equal(backtest.scores, other.scores)
    assert other.scores.n.item() == 2
    with pytest.raises(ValueError, match="No matching"):
        evaluate_classification(frame, as_of="2026-01-01")


def test_single_policy_and_tie_breaking_use_column_order():
    costs = _costs().assign(wait=0.7)[["wait", "inspect"]]
    assert class_decisions(_history(), costs).action.eq("wait").all()
    one = class_decisions(_history(), costs[["inspect"]])
    assert one.action.eq("inspect").all()


@pytest.mark.parametrize(
    "costs",
    [
        pd.DataFrame(),
        _costs().rename(index={"south": "west"}),
        _costs().rename(index={"south": "north"}),
        _costs().rename(columns={"north": "inspect"}),
        _costs().rename(columns={"inspect": " "}),
        _costs().assign(north=True),
        _costs().assign(north=-1),
        _costs().assign(inspect=np.inf),
        _costs().assign(north=2**53 + 1),
    ],
)
def test_reject_invalid_cost_matrix(costs):
    with pytest.raises(ValueError):
        class_decisions(_history(), costs)


@pytest.mark.parametrize(
    "change",
    [
        {"as_of": True},
        {"as_of": "2026-01-05T01:00:00Z"},
        {"by": ("actual",)},
        {"bins": 0},
        {"bins": 2.2},
        {"bins": 10001},
    ],
)
def test_invalid_evaluation_settings(change):
    with pytest.raises(ValueError):
        evaluate_classification(_history(), **{"as_of": "2026-01-05", **change})


def test_ambiguous_embedded_labels_or_release_times():
    frame = _history()
    alternate = frame.assign(model="other", actual="idle")
    ambiguous = pd.concat([frame, alternate])
    with pytest.raises(ValueError, match="Conflicting actual"):
        evaluate_classification(ambiguous, as_of="2026-01-05")
    with pytest.raises(ValueError, match="Conflicting actual"):
        forecast.classification_scores(ambiguous, by=("horizon",))
    alternate["available_at"] += pd.Timedelta(days=30)
    with pytest.raises(ValueError, match="Conflicting release"):
        evaluate_classification(
            pd.concat([frame, alternate]), as_of="2026-01-05"
        )
    for column in ("ds", "horizon"):
        other = frame.assign(model="other")
        other[column] = frame[column].iloc[::-1].to_numpy()
        with pytest.raises(ValueError, match="Conflicting forecast"):
            class_decisions(pd.concat([frame, other]), _costs())


def test_invalid_label_tables_and_duplicate_keys():
    frame = _history()
    labels = _labels(frame)
    invalid = [
        labels.drop(columns="y"),
        labels.assign(unique_id=1),
        labels.assign(available_at=pd.NaT),
        labels.assign(available_at=frame.ds.dt.tz_localize("UTC")),
        labels.assign(available_at=frame.ds - pd.Timedelta(days=1)),
        pd.concat([labels, labels]),
        labels.assign(y=None),
    ]
    for table in invalid:
        with pytest.raises(ValueError):
            evaluate_classification(
                _live(frame), as_of="2026-01-05", labels=table
            )
    with pytest.raises(ValueError, match="separate"):
        evaluate_classification(frame, as_of="2026-01-05", labels=labels)
    with pytest.raises(ValueError, match="Supply actual"):
        evaluate_classification(_live(frame), as_of="2026-01-05")


def test_invalid_forecasts_and_masked_probabilities():
    for frame in (
        _history().iloc[:0],
        _history().assign(action="inspect"),
        _history().assign(prob_south=0),
        _history().assign(prediction="unknown"),
    ):
        with pytest.raises(ValueError):
            class_decisions(frame, _costs())
    with pytest.raises(ValueError, match="Masked"):
        metrics.probabilities(np.ma.array([[0, 1]], mask=[[True, False]]), 1, 2)


def test_extreme_costs_keep_averages_in_range():
    value = np.finfo(float).max
    costs = _costs()[["inspect"]].assign(inspect=value)
    report = evaluate_classification(
        _history().iloc[:3], as_of="2026-01-05", costs=costs
    )
    assert report.scores.mean_expected_cost.item() == value
    assert report.scores.mean_realized_cost.item() == value
