# SPDX-License-Identifier: SUL-1.0
"""Black-box tests of release-aware voting and direction-based selection."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2020-01-01", periods=48), "y": range(48)}
    )


def _move(amount):
    def predict(history, future, *, freq):
        assert freq == "D"
        base = history.groupby("unique_id")["y"].last()
        return future.assign(prediction=future["unique_id"].map(base) + amount)

    return predict


@pytest.mark.parametrize(
    ("moves", "expected"),
    [
        ([0, 0, 0], 0),
        ([1, -2, 0], 1),
        ([0, 2, 1, -99], 1),
        ([8, 2, 3, -5], 3),
        ([-1, 2, 5, -4], -4),
        ([0, -1, -3, 5, 2], -3),
    ],
)
def test_vote(moves, expected):
    models = {str(i): _move(x) for i, x in enumerate(moves)}
    result = forecast.run(_data(), models, horizon=2, windows=1, direction=True)
    vote = result.future.query("model == 'vote'")
    assert vote.prediction.tolist() == [47 + expected] * 2


def test_direction_before_magnitude():
    models = {"down": _move(-0.1), "far": _move(12), "up": _move(10)}
    common = dict(horizon=1, windows=3, ensemble=False)
    magnitude = forecast.run(_data(), models, **common)
    result = forecast.run(_data(), models, direction=True, **common)
    assert magnitude.future.selected_model.dropna().item() == "down"
    assert result.future.selected_model.dropna().item() == "up"
    assert result.leaderboard.model.iloc[0] == "up"
    assert result.backtest.selected_model.dropna().tolist() == [
        "down",
        "up",
        "up",
    ]


def test_delayed_release_and_future_changes():
    data = _data()
    data["available_at"] = data.ds + pd.to_timedelta(
        np.ones(len(data)), unit="D"
    )
    models = {"down": _move(-1), "up": _move(3)}
    args = dict(horizon=1, windows=2, direction=True, ensemble=False)
    result = forecast.run(data, models, **args)
    assert result.backtest.selected_model.dropna().tolist() == ["down"] * 2
    assert result.future.selected_model.dropna().item() == "up"
    assert result.future.reference.tolist() == [46] * 3
    data.loc[47, "y"] = -1000
    changed = forecast.run(data, models, **args)
    pd.testing.assert_frame_equal(result.future, changed.future)


def test_multiseries_direction_oracle():
    rng = np.random.default_rng(8912)
    data = pd.concat([_data().assign(unique_id=key) for key in ("a", "b")])
    data["y"] = rng.integers(-3, 4, len(data))
    delays = rng.integers(0, 4, len(data))
    data["available_at"] = data.ds + pd.to_timedelta(delays, unit="D")
    models = {"up": _move(1), "flat": _move(0), "down": _move(-1)}
    result = forecast.run(
        data, models, horizon=3, windows=12, step=1, direction=True
    )
    frame = pd.concat(
        [
            result.backtest,
            result.future.assign(available_at=pd.Timestamp.max, actual=0.0),
        ],
        ignore_index=True,
    )
    for _, group in frame.groupby(["unique_id", "horizon"]):
        for row in group[group.model == "auto"].itertuples():
            prior = group[group.available_at < row.origin]
            truth = np.sign(prior.actual - prior.reference)
            wrong = np.sign(prior.prediction - prior.reference) != truth
            errors = (prior.actual - prior.prediction).abs()

            losses = {}
            for name in [*models, "ensemble", "vote"]:
                mask = prior.model == name
                losses[name] = (wrong[mask].sum(), errors[mask].sum())
            assert row.selected_model == min(losses, key=losses.get)


def test_defaults_include_classifier():
    result = forecast.run(_data(), horizon=1, windows=2, direction=True)
    assert {"classifier", "vote", "auto"} <= set(result.leaderboard.model)
    assert "miss_rate" in result.leaderboard


def test_direction_options():
    with pytest.raises(ValueError, match="direction"):
        forecast.run(_data(), horizon=1, windows=1, direction="no")
    with pytest.raises(ValueError, match="vote"):
        forecast.run(
            _data(), {"vote": _move(1)}, horizon=1, windows=1, direction=True
        )


def test_unanimous_decimal_ensemble_stays_flat():
    models = {str(i): forecast.seasonal(1) for i in range(3)}
    result = forecast.run(
        _data().assign(y=0.1), models, horizon=1, windows=3, direction=True
    )
    assert result.leaderboard["n_misses"].eq(0).all()
    assert result.future["prediction"].eq(0.1).all()
