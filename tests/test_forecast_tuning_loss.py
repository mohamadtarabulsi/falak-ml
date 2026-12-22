# SPDX-License-Identifier: SUL-1.0
"""Custom model selection, release cutoffs and sampler callbacks."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data(size=12):
    dates = pd.date_range("2025-01-01", periods=size)
    return pd.DataFrame(
        {"ds": dates, "available_at": dates, "y": np.arange(1.0, size + 1)}
    )


def _constant(value):
    def predict(history, future, *, freq):
        assert not history.empty and freq == "D"
        return future[["unique_id", "ds"]].assign(prediction=value)

    return predict


def _tune(data, models=None, **options):
    return forecast.tune(
        data, models, horizon=3, windows=3, holdout=1, step=1, **options
    )


def test_asymmetric_cost_uses_exact_history_and_released_targets():
    """Check overlapping leads, embargoed targets and an adversarial loss."""
    data = _data()
    data.loc[7, "available_at"] = data.ds[9]
    data.loc[5, "available_at"] = data.ds[6]
    data["sale"] = data.y % 2
    data["known_at"] = pd.Timestamp("2024-12-01")
    models = {"near": _constant(8), "safe": _constant(10)}
    options = dict(max_history=3, known=("sale",))
    assert _tune(data, models, **options).best_model == "near"
    log = []

    def cost(rows, *, train_df):
        assert (train_df.sale == train_df.y % 2).all()
        log.append(
            (
                rows.model[0],
                rows.origin[0].day,
                train_df.y.tolist(),
                rows.actual.tolist(),
            )
        )
        for date in train_df.attrs.get("forecast_releases", ()):
            assert date < rows.origin[0]
        difference = rows.prediction - rows.actual
        rows["actual"] = 0
        train_df["y"] = 0
        return np.maximum(difference, -20 * difference).mean()

    result = _tune(data, models, loss=cost, **options)
    assert log == [
        (name, day, history, truth)
        for day, history, truth in (
            (7, [3, 4, 5], [7, 9]),
            (8, [5, 6, 7], [9]),
            (9, [5, 6, 7], [9]),
        )
        for name in models
    ] + [("safe", 10, [5, 6, 7], [10, 11, 12])]
    assert result.best_model == "safe"
    assert result.validation.loss.tolist() == pytest.approx([4 / 3, 50.5 / 3])
    assert result.validation.mae.tolist() == pytest.approx([1.5, 1])
    assert result.holdout.loss.item() == 20
    assert result.predictions.actual.tolist() == [10, 11, 12]
    assert data.y.tolist() == list(range(1, 13))
    data.loc[7, "y"] = 1e6
    data.loc[9:, "y"] = 1e6
    changed = _tune(data, models, loss=cost, **options)
    pd.testing.assert_frame_equal(result.validation, changed.validation)
    assert changed.holdout.loss.item() > 1e6


def test_origins_with_no_released_forecasts_are_excluded():
    """Each origin gets one vote, even if a series or lead is missing."""
    first = _data().assign(unique_id="one")
    second = _data().assign(unique_id="two")
    first.loc[8, "available_at"] = first.ds[9]
    second.loc[7:8, "available_at"] = first.ds[9]
    panel = pd.concat([second, first], ignore_index=True)
    seen = []

    def count(rows, *, train_df):
        assert set(train_df.unique_id) == {"one", "two"}
        seen.append(rows.origin[0].day)
        return len(rows)

    result = _tune(panel, {"static": _constant(2)}, loss=count)
    assert seen == [7, 8, 10]
    assert result.validation.n.item() == 4
    assert result.validation.loss.item() == 2
    assert result.holdout.loss.item() == 6


def test_ties_use_candidate_order_and_extreme_losses_remain_finite():
    def reward(rows, *, train_df):
        assert not rows.empty and not train_df.empty
        return -np.finfo(float).max

    models = {"z": _constant(90), "a": _constant(8)}
    result = _tune(_data(), models, loss=reward)
    assert result.validation.loss.tolist() == [-np.finfo(float).max] * 2
    assert result.best_model == "z"


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.bool_(True),
        None,
        np.nan,
        np.inf,
        np.array(1.0),
        [1],
        1j,
        10**400,
        np.timedelta64(1, "s"),
    ],
)
def test_non_scalar_or_non_finite_losses_are_rejected_even_with_skip(value):
    with pytest.raises(ValueError, match="one finite real"):
        _tune(
            _data(),
            {"single": _constant(8)},
            loss=lambda *_args, **_kwargs: value,
            on_error="skip",
        )


@pytest.mark.parametrize(
    "incompatible",
    [
        {"metric": "smape"},
        {"direction": True},
        {"direction_penalty": 0},
        {"horizon_weight": [1, 1, 1]},
    ],
)
def test_only_one_ranking_rule(incompatible):
    with pytest.raises(ValueError, match="loss cannot"):
        _tune(_data(), loss=sum, **incompatible)


@pytest.mark.parametrize("key", ["loss", "on_trial", "sampler_factory"])
def test_invalid_hook_fails_before_forecasting(key):
    with pytest.raises(ValueError, match=f"{key} must be callable"):
        _tune(_data(), **{key: 1})


@pytest.mark.parametrize("key", ["on_trial", "sampler_factory"])
@pytest.mark.parametrize(
    "search", [None, forecast.auto_search(sampler="random")]
)
def test_sampler_hooks_must_have_an_optuna_study(key, search):
    with pytest.raises(ValueError, match=f"{key} requires"):
        _tune(_data(), suggest=search, **{key: sum})


def test_sampler_receives_custom_loss_and_failure_before_early_stop():
    optuna = pytest.importorskip("optuna")
    completed = []

    def on_trial(name, family, trial):
        assert family is None
        completed.append((name, trial.state.name, trial.value))
        trial.params.clear()

    def sampler(family, seed):
        assert family is None and seed == 79
        return optuna.samplers.RandomSampler(seed=seed)

    def broken(*_args, **_kwargs):
        raise ArithmeticError("bad forecast")

    def propose(trial):
        value = trial.suggest_int("amount", 5, 10)
        return broken if trial.number == 1 else _constant(value)

    def cost(rows, *, train_df):
        assert not train_df.empty
        return -rows.origin[0].day

    result = _tune(
        _data(),
        suggest=propose,
        trials=5,
        seed=79,
        on_error="skip",
        sampler_factory=sampler,
        on_trial=on_trial,
        patience=1,
        loss=cost,
    )
    assert completed == [
        ("trial-1", "COMPLETE", -8),
        ("trial-2", "FAIL", None),
        ("trial-3", "COMPLETE", -8),
    ]
    assert result.best_model == "trial-1"
    assert result.holdout.loss.item() == -10
    assert result.failures.model.tolist() == ["trial-2"]
    assert "amount" in result.best_params


def test_independent_studies_per_family_and_repeatable_seed():
    optuna = pytest.importorskip("optuna")
    calls = []
    finished = []

    def sampler(name, seed):
        calls.append((name, seed))
        return optuna.samplers.RandomSampler(seed=seed)

    def on_trial(name, family, trial):
        assert family == trial.params["model"]
        finished.append((name, family, trial.number, trial.value))

    def run():
        return _tune(
            _data(60),
            suggest=forecast.auto_search(("ridge", "svr"), sampler="tpe"),
            trials=4,
            seed=2**32 - 1,
            sampler_factory=sampler,
            on_trial=on_trial,
        )

    result = run()
    assert calls == [("ridge", 2**32 - 1), ("svr", 0)]
    board = result.validation.set_index("model")
    assert finished == [
        (name, family, index // 2, board.at[name, "mae"])
        for index, name in enumerate(result.parameters)
        for family in [("ridge", "svr")[index % 2]]
    ]
    repeated = run()
    assert result.parameters == repeated.parameters
    pd.testing.assert_frame_equal(result.validation, repeated.validation)


def test_invalid_and_shared_samplers_fail_before_search():
    optuna = pytest.importorskip("optuna")
    suggest = forecast.auto_search(("ridge", "svr"), sampler="tpe")
    shared = optuna.samplers.RandomSampler()
    with pytest.raises(ValueError, match="fresh sampler"):
        _tune(_data(), suggest=suggest, sampler_factory=lambda *_: shared)
    with pytest.raises(ValueError, match="Optuna sampler"):
        _tune(_data(), suggest=suggest, sampler_factory=lambda *_: 3)
