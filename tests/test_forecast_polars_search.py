# SPDX-License-Identifier: SUL-1.0
"""Check release-safe native scoring, tuning and Optuna study recovery."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast

pl = pytest.importorskip("polars")

_OPTIONS = dict(horizon=2, windows=2, holdout=1, freq=1, lags=(1,))


def _sales():
    steps = np.arange(40)
    return pl.DataFrame(
        {
            "unique_id": ["shop"] * 40,
            "ds": steps,
            "y": steps + 10,
            "available_at": steps,
        }
    )


def _ridge(trial):
    return Ridge(alpha=trial.suggest_float("alpha", 0.01, 4)), {"lags": (1, 2)}


def test_fold_loss_sees_only_released_history():
    """A delayed label can enter the next fold, never the previous fold."""
    history = _sales().with_columns(
        available_at=pl.when(pl.col("ds") == 34).then(36).otherwise("ds")
    )
    seen = []

    def score(fold, *, train_df):
        assert isinstance(fold, pl.DataFrame)
        assert train_df.columns == ["unique_id", "ds", "y", "available_at"]
        origin = fold["origin"].unique().item()
        assert train_df.equals(
            history.filter(pl.col("available_at") < origin).cast(
                train_df.schema
            )
        )
        seen.append((origin, train_df.height))
        return (fold["prediction"] - 48).abs().mean() + origin

    choices = {
        str(n): DummyRegressor(strategy="constant", constant=n)
        for n in (45, 48)
    }
    result = forecast.tune_polars(
        history.lazy(), choices, loss=score, **_OPTIONS
    )
    assert result.best_model == "48"
    assert result.best_params == {}
    assert result.leaderboard["loss"].to_list() == [35.0, 38.0]
    assert result.holdout["loss"].item() == 38.0
    assert seen == [(34, 34), (36, 35)] * 2 + [(38, 38)]
    assert result.fitted.predict()["prediction"].to_list() == [48, 48]


def test_nanosecond_automatic_search():
    """Origin filtering must retain one-nanosecond precision at midnight."""
    step = 86_400_000_000_000
    midnight = pl.col("ds") * step
    sales = _sales().with_columns(
        ds=midnight.cast(pl.Datetime("ns")),
        available_at=(midnight + step - 1).cast(pl.Datetime("ns")),
    )

    def score(test, *, train_df):
        cutoff = test["origin"].cast(pl.Int64).min()
        assert train_df["available_at"].cast(pl.Int64).max() == cutoff - 1
        return (test["prediction"] - test["y"]).abs().mean()

    tuned = forecast.auto_polars(
        sales,
        families=["linear", "ridge"],
        strategies=["direct"],
        horizon=2,
        windows=2,
        lags=(1,),
        loss=score,
    )
    board = tuned.leaderboard
    np.testing.assert_allclose(board["mae"], board["loss"])
    assert tuned.best_model == "linear_direct"


def test_family_studies_and_winning_refit():
    """Use one independent sampler per family and a shared trial hook."""
    optuna = pytest.importorskip("optuna")
    seeds = []
    events = []

    def sampler(family, seed):
        seeds.append((family, seed))
        return optuna.samplers.RandomSampler(seed=seed)

    def log(name, family, trial):
        events.append((name, family, trial))

    result = forecast.tune_polars(
        _sales(),
        suggest={"ridge": _ridge, "baseline": lambda _: DummyRegressor()},
        seed=11,
        trials=3,
        sampler_factory=sampler,
        on_trial=log,
        **_OPTIONS,
    )
    assert seeds == [("ridge", 11), ("baseline", 12)]
    assert [f for _, f, _ in events] == ["ridge", "baseline", "ridge"]
    assert [t.number for _, _, t in events] == [0, 0, 1]
    for name, _, trial in events:
        row = result.leaderboard.filter(pl.col("model") == name)
        assert trial.value == pytest.approx(row["mae"].item())
        assert trial.params == result.parameters[name]
    alpha = result.best_params["alpha"]
    single = forecast.fit_polars(
        _sales(), {"check": Ridge(alpha=alpha)}, lags=(1, 2), freq=1, horizon=2
    )
    np.testing.assert_allclose(
        result.fitted.predict()["prediction"], single.predict()["prediction"]
    )


def test_disk_study_replays_incumbent_without_duplicate_draw(tmp_path):
    """Replay only on the same selection problem with a fresh held-out tail."""
    optuna = pytest.importorskip("optuna")
    storage = f"sqlite:///{tmp_path}/study.db"
    config = dict(
        suggest=_ridge,
        storage=storage,
        study_name="daily",
        trials=2,
        loss=lambda test, **_: (test["prediction"] - test["y"]).abs().max(),
        **_OPTIONS,
    )
    result = forecast.tune_polars(_sales(), **config)
    fresh = _sales().with_columns(
        y=pl.when(pl.col("ds") >= 38).then(1000).otherwise("y")
    )
    events = []
    other = forecast.tune_polars(
        fresh,
        resume=True,
        on_trial=lambda *event: events.append(event),
        **config,
    )
    assert other.parameters["trial-1"] == result.best_params
    assert len(events) == 1 and events[0][0] == "trial-2"
    assert other.holdout["loss"].item() > 900
    database = optuna.storages.RDBStorage(storage)
    study = optuna.load_study(storage=database, study_name="daily")
    assert len(study.trials) == 3
    database.engine.dispose()
    with pytest.raises(ValueError, match="incompatible"):
        forecast.tune_polars(
            fresh.with_columns(y=pl.col("y") + 1), resume=True, **config
        )


@pytest.mark.parametrize("bad", [True, np.inf, [1, 2], float("nan")])
def test_bad_loss_recorded_as_failed_trial(bad):
    optuna = pytest.importorskip("optuna")
    events = []
    with pytest.raises(ValueError, match="finite real"):
        forecast.tune_polars(
            _sales(),
            suggest=_ridge,
            loss=lambda *_, **__: bad,
            on_trial=lambda *args: events.append(args),
            **_OPTIONS,
        )
    assert events[0][2].state == optuna.trial.TrialState.FAIL


@pytest.mark.parametrize(
    "options",
    [
        {"seed": True},
        {"trials": 2},
        {"loss": 3},
        {"loss": max, "metric": "smape"},
        {"loss": max, "direction": True},
        {"on_trial": print},
        {"suggest": _ridge, "models": {"fit": Ridge()}},
        {"suggest": {}},
        {"suggest": {"a": 2}},
        {"suggest": {"a": _ridge, "b": _ridge}, "trials": 1},
        {"suggest": _ridge, "configurations": {}},
        {"suggest": _ridge, "fit_kwargs": {}},
    ],
)
def test_reject_conflicting_search_controls(options):
    with pytest.raises(ValueError):
        forecast.tune_polars(_sales(), **_OPTIONS, **options)
