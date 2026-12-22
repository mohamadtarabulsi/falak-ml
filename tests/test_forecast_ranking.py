# SPDX-License-Identifier: SUL-1.0
"""Measure ranking tradeoffs and check the information used for selection."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2024-01-01", periods=50), "y": np.arange(50.0)}
    )


def _constant(value):
    def predict(history, future, *, freq):
        assert len(history) and freq == "D"
        return future.assign(prediction=value)

    return predict


_MODELS = {"near": _constant(44), "far": _constant(60)}
_VALUE = forecast.Ranking(1, 0, 0, 0, 0)


def _rows():
    return (
        forecast.backtest(
            _data(), _MODELS, horizon=2, windows=4, metric="balanced"
        )
        .query("model in ['near', 'far']")
        .reset_index(drop=True)
    )


@pytest.mark.parametrize(
    "metric,winner", [("balanced", "far"), (_VALUE, "near")]
)
def test_decisions_precede_holdout(metric, winner):
    """The chosen weights apply to tuning and blending before the holdout."""
    data = _data()
    options = dict(horizon=1, windows=3, holdout=2, metric=metric)
    fit = forecast.auto_forecast(
        data, _MODELS, ensemble_size=1, level=None, **options
    )
    tuned = forecast.tune(data, _MODELS, **options)
    assert fit.weights == {winner: 1.0}
    assert tuned.best_model == winner
    assert fit.validation.loss.is_monotonic_increasing
    assert "score" in fit.validation
    data.loc[48:, "y"] = -1e5
    changed = forecast.auto_forecast(
        data, _MODELS, ensemble_size=1, level=None, **options
    )
    pd.testing.assert_frame_equal(changed.validation, fit.validation)
    assert changed.weights == fit.weights


def test_live_and_report():
    result = forecast.run(
        _data(),
        _MODELS,
        horizon=1,
        windows=3,
        ensemble=False,
        select=True,
        metric="balanced",
        level=None,
    )
    assert result.future.query("model == 'auto'").prediction.item() == 60
    assert "Balanced score" in forecast.report(result)
    assert result.leaderboard.score.is_monotonic_decreasing


def test_scores_have_fixed_units_and_transparent_weights():
    frame = _rows()
    board = forecast.rank(frame).set_index("model")
    assert board.loc["near", "mae"] < board.loc["far", "mae"]
    assert board.loc["near", "error_direction"] > 0
    assert board.loc["far", "error_direction"] == 0
    assert board.loc["far", "score"] > board.loc["near", "score"]
    manual = np.zeros(len(board))
    names = ("value", "direction", "bias", "large_errors", "worst_horizon")
    for name in names:
        manual += board["weight_" + name] * board["error_" + name]
    np.testing.assert_allclose(board.loss, manual)
    np.testing.assert_allclose(100 * (1 - manual), board.score)
    np.testing.assert_allclose(board.error_value * 200, board.smape)
    terrible = frame[frame.model == "near"].assign(
        model="other", prediction=-1e6
    )
    extra = pd.concat([terrible, frame]).sample(frac=1, random_state=0)
    others = forecast.rank(extra).set_index("model")
    pd.testing.assert_frame_equal(others.loc[board.index], board)


def test_scale_and_group_order():
    frame = _rows()
    large = frame.assign(unique_id="large")
    for column in ("reference", "prediction", "actual"):
        large[column] *= 1e5
    combined = pd.concat([frame, large]).sample(frac=1, random_state=2)
    board = forecast.rank(combined, by=["horizon", "unique_id"])
    assert len(board) == 8
    scores = board.pivot(
        index=["model", "horizon"], columns="unique_id", values="score"
    )
    np.testing.assert_allclose(scores.iloc[:, 0], scores.iloc[:, 1])
    for _, group in board.groupby(["unique_id", "horizon"]):
        assert group.score.is_monotonic_decreasing


def test_perfect_and_zero_outcomes():
    frame = _rows().assign(actual=0.0, prediction=0.0, reference=0.0)
    frame["lower"] = frame["upper"] = 0.0
    board = forecast.rank(frame, level=0.9, interval_weight=0.25)
    assert (board.score == 100).all()
    assert (board.interval_score == 0).all()
    assert (board.weight_interval == 0.25).all()


def test_interval_score_rewards_sharp_reliable_bounds():
    frame = _rows()
    frame["lower"] = frame.actual - 1
    frame["upper"] = frame.actual + 1
    frame.loc[frame.model == "far", "upper"] -= 2
    board = forecast.rank(frame, level=0.8, interval_weight=1)
    assert board.model.tolist() == ["near", "far"]
    np.testing.assert_allclose(board.interval_score, [2, 10])
    assert (board.weight_value == 0).all()


@pytest.mark.parametrize("column", ["actual", "reference", "available_at"])
def test_outcomes_must_agree(column):
    frame = _rows()
    frame.loc[0, column] += (
        pd.Timedelta(1, unit="D") if column == "available_at" else 1
    )
    with pytest.raises(ValueError):
        forecast.rank(frame)


def test_missing_outcomes():
    frame = _rows()
    with pytest.raises(ValueError):
        forecast.rank(frame.iloc[1:])
    with pytest.raises(ValueError):
        forecast.rank(frame.drop(columns="reference"))
    with pytest.raises(ValueError):
        forecast.rank(pd.concat([frame, frame]))
    with pytest.raises(ValueError):
        forecast.rank(frame.iloc[:0])


@pytest.mark.parametrize(
    "options",
    [
        {"weights": {}},
        {"level": 0},
        {"level": 0.9},
        {"interval_weight": 0.3},
        {"interval_weight": 1.01},
        {"interval_weight": True},
        {"by": ["model"]},
        {"by": "unique_id"},
    ],
)
def test_invalid_comparisons(options):
    with pytest.raises(ValueError):
        forecast.rank(
            _rows().drop(columns=["lower", "upper"], errors="ignore"), **options
        )


@pytest.mark.parametrize("value", [np.inf, np.nan, -1, True, "a", 0])
def test_invalid_weights(value):
    with pytest.raises(ValueError):
        forecast.Ranking(value, 0, 0, 0, 0)


@pytest.mark.parametrize(
    "option", [{"direction": True}, {"direction_penalty": 2}]
)
def test_conflicting_priorities(option):
    with pytest.raises(ValueError):
        forecast.run(
            _data(), _MODELS, horizon=1, windows=3, metric="balanced", **option
        )


@pytest.mark.parametrize("column", ["actual", "available_at", "reference"])
def test_consistent_across_leads(column):
    """All candidates can agree with each other yet use inconsistent truth."""
    rows = forecast.backtest(_data(), _MODELS, horizon=2, windows=3, step=1)
    rows.loc[rows.horizon == 2, column] += (
        np.timedelta64(1, "D") if column == "available_at" else 1
    )
    with pytest.raises(ValueError):
        forecast.rank(rows)


def test_training_must_be_in_the_past():
    rows = _rows()
    with pytest.raises(ValueError, match="train_end"):
        forecast.rank(rows.assign(train_end=rows.origin))


def test_large_finite_errors():
    result = forecast.run(
        _data(),
        {"first": _constant(1e308), "better": _constant(9.5e307)},
        horizon=1,
        windows=3,
        ensemble=False,
        select=True,
        level=None,
    )
    chosen = result.future.query("model == 'auto'")
    assert chosen.selected_model.item() == "better"


def test_large_penalty_for_one_miss():
    """The mean loss is representable, even if one penalized error is not."""

    def late_miss(history, future, *, freq):
        assert freq == "D"
        return future.assign(prediction=-1e308 if len(history) == 49 else 50.0)

    result = forecast.run(
        _data(),
        {"bad": late_miss, "good": _constant(1e307)},
        horizon=1,
        windows=3,
        ensemble=False,
        direction_penalty=1e308,
        select=True,
        level=None,
    )
    chosen = result.future.query("model == 'auto'")
    assert chosen.selected_model.item() == "good"
    loss = result.leaderboard.query("model == 'bad'").loss.item()
    assert loss == pytest.approx(1e308 * (2 / 3))


@pytest.mark.parametrize(
    "metric,penalty", [("balanced", None), ("mae", 1.5), ("smape", 22)]
)
def test_choose_from_strictly_released(metric, penalty):
    """Compare each rolling decision to a fresh ranking of released results."""
    data = _data()
    rng = np.random.default_rng(777)
    data["y"] = rng.normal(size=len(data))
    delays = rng.integers(0, 5, len(data)).astype("timedelta64[D]")
    data["available_at"] = data.ds.to_numpy() + delays
    result = forecast.run(
        data,
        {"left": _constant(-1.1), "right": _constant(0.87)},
        horizon=2,
        windows=7,
        step=1,
        metric=metric,
        direction_penalty=penalty,
        ensemble=True,
        select=True,
        level=None,
    )
    history = result.backtest.query("model != 'auto'")
    rows = pd.concat(
        [result.backtest, result.future], join="inner", ignore_index=True
    )
    for row in rows.query("model == 'auto'").itertuples():
        released = history[
            (history.horizon == row.horizon)
            & (history.available_at < row.origin)
        ]
        if released.empty:
            expected = "left"
        elif penalty is None:
            expected = forecast.rank(released).model.iat[0]
        else:
            scores = forecast.scores(released, smape=True, direction=True)
            loss = scores[metric] + penalty * scores.miss_rate
            expected = scores.loc[loss.idxmin(), "model"]
        assert row.selected_model == expected


def test_never_released_labels_are_not_evaluated_for_selection():
    """A still-hidden label would overflow if scored against the first model."""
    data = _data()
    data.loc[data.index[-1], "y"] = 1e308
    rows = forecast.backtest(
        data,
        {"first": _constant(-1e308), "second": _constant(-1)},
        horizon=1,
        windows=1,
        ensemble=False,
        select=True,
        level=None,
    )
    assert rows.query("model == 'auto'").selected_model.item() == "first"
