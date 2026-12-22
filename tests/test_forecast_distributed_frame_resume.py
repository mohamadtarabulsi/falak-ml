# SPDX-License-Identifier: SUL-1.0
"""Recovery of completed trials across Dask clusters and ranking changes."""

import contextlib
import time

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _distributed_ranks as ranks
from falak_ml.forecast import distributed_frame_cv as cv
from falak_ml.forecast.distributed_frame_tuning import (
    tune_distributed_frame,
)
from falak_ml.forecast.pooled import distributed_model


@contextlib.contextmanager
def _cluster():
    """Starts a local scheduler and two independent worker processes."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("lightgbm.dask")
    with distributed.LocalCluster(
        host="127.0.0.1",
        processes=True,
        n_workers=2,
        threads_per_worker=1,
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        memory_limit=0,
    ) as cluster:
        with distributed.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(2, timeout=30)
            yield client


def _models(client):
    """Returns distinct tree settings with a common validation schedule."""
    lgb = pytest.importorskip("lightgbm.dask")
    return {
        name: distributed_model(
            client,
            partitions=2,
            lags=[1, 2],
            windows=[3],
            ewm=[],
            calendar=False,
            estimator=lgb.DaskLGBMRegressor(
                n_estimators=1,
                min_child_samples=3,
                num_leaves=2,
                verbosity=-1,
                learning_rate=rate,
            ),
        )
        for name, rate in (("small", 0.1), ("large", 0.8))
    }


def _panel():
    """Overlaps validation and holdout and delays two observations."""
    dates = pd.date_range("2025-01-01", periods=52)
    frame = pd.MultiIndex.from_product(
        [["a", "b", "c"], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    frame["promo"] = np.random.default_rng(3).integers(0, 2, len(frame))
    frame["known_at"] = dates[0] - pd.Timedelta(1, "D")
    frame["available_at"] = frame["ds"]
    frame.loc[46, "available_at"] = dates[48]
    frame.loc[49, "available_at"] = dates[50]
    frame["y"] = 10.0 * frame["promo"]
    frame["weight"] = np.arange(len(frame)) % 3 + 1
    return frame


def _search(data, models, checkpoint_dir, **kwargs):
    dd = pytest.importorskip("dask.dataframe")
    shuffled = data.sample(frac=1, random_state=42).reset_index(drop=True)
    return tune_distributed_frame(
        dd.from_pandas(shuffled, npartitions=5, sort=False),
        models,
        horizon=2,
        windows=2,
        holdout=1,
        known=["promo"],
        sample_weight="weight",
        step=1,
        refit=False,
        checkpoint_dir=checkpoint_dir,
        **kwargs,
    )


def test_restart_on_new_workers(monkeypatch, tmp_path):
    """Completes the second trial after a failure, with a different metric."""
    data = _panel()
    calls = []
    run = cv._run  # pylint: disable=protected-access

    def interrupt(plan, lineup, *args):
        calls.append(tuple(lineup))
        if len(calls) == 2:
            raise RuntimeError("injected failure")
        return run(plan, lineup, *args)

    monkeypatch.setattr(cv, "_run", interrupt)
    with _cluster() as client, pytest.raises(RuntimeError, match="injected"):
        _search(data, _models(client), tmp_path)

    assert calls == [("small",), ("large",)]
    assert [p.stat().st_size for p in tmp_path.iterdir()] == [64]
    with _cluster() as client:
        models = _models(client)
        options = {"metric": "smape", "direction_penalty": 0.15}
        result = _search(data, models, tmp_path, **options)
        assert calls[2:] == [("large",), (result.best_model,)]
        assert result.resumed == ("small",)
        assert result.validation["n"].eq(7).all()
        fresh = _search(data, models, None, **options)
        assert not fresh.resumed
        pd.testing.assert_frame_equal(result.validation, fresh.validation)
        pd.testing.assert_frame_equal(result.holdout, fresh.holdout)

        # Unreleased validation truth and later holdout truth are invisible
        # to ranking. The winner must still be evaluated on the latest rows.
        data.loc[49:51, "y"] += 100
        again = _search(data, models, tmp_path, **options)
        assert again.resumed == tuple(models)
        pd.testing.assert_frame_equal(result.validation, again.validation)
        assert again.holdout["mae"].iat[0] > result.holdout["mae"].iat[0]
        held_out = client.compute(again.predictions).result()
        assert held_out["actual"].max() >= 100


def test_scores_from_other_workers_are_not_saved(monkeypatch, tmp_path):
    """A worker leaves in the first trial and is missing in the second."""
    run = cv._run  # pylint: disable=protected-access
    data = _panel()
    with _cluster() as client:

        def leave(*args):
            rows = run(*args)
            if len(client.nthreads()) == 2:
                client.retire_workers([min(client.nthreads())])
            return rows

        monkeypatch.setattr(cv, "_run", leave)
        monkeypatch.setattr(ranks, "_RETURN", 0.0)
        result = _search(data, _models(client), tmp_path)
        assert len(client.nthreads()) == 1
        assert set(result.validation["model"]) == {"small", "large"}
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("saved", [True, False])
def test_replaced_worker_repeats_the_step(monkeypatch, tmp_path, saved):
    """Gives the uninterrupted answer when a worker is replaced."""
    run = cv._run  # pylint: disable=protected-access
    data = _panel()
    calls = []
    folder = tmp_path if saved else None
    monkeypatch.setattr(ranks, "_RETURN", 600.0)
    with _cluster() as client:
        expected = _search(data, _models(client), None)

        def replace(plan, lineup, *args):
            rows = run(plan, lineup, *args)
            calls.append(tuple(lineup))
            if len(calls) % 2:
                client.cluster.scale(1)
                while len(client.nthreads()) > 1:
                    time.sleep(0.05)
                client.cluster.scale(2)
            return rows

        monkeypatch.setattr(cv, "_run", replace)
        result = _search(data, _models(client), folder)
        steps = [("small",), ("large",)] if saved else [("small", "large")]
        steps.append((expected.best_model,))
        assert calls == [step for step in steps for _ in range(2)]
        assert len(list(tmp_path.iterdir())) == 2 * saved
        for name in ("validation", "holdout"):
            pd.testing.assert_frame_equal(
                getattr(result, name), getattr(expected, name)
            )


def test_invalidations(monkeypatch, tmp_path):
    """A cache hit requires the same validated inputs and intact records."""
    data = _panel()
    with _cluster() as client:
        models = {"tree": _models(client)["small"]}
        result = _search(data, models, tmp_path)
        assert not result.resumed

        def retrain(*args):
            assert len(args[2]) == 2  # Validation. The holdout has one fold.
            raise RuntimeError("retrained")

        monkeypatch.setattr(cv, "_run", retrain)
        for index, column in ((6, "weight"), (48, "y"), (50, "promo")):
            revised = data.copy()
            revised.loc[index, column] += 1
            with pytest.raises(RuntimeError, match="retrained"):
                _search(revised, models, tmp_path)

        late = data.copy()
        late.loc[48, "known_at"] = late.loc[48, "ds"]
        with pytest.raises(ValueError, match="known_at"):
            _search(late, models, tmp_path)

        changed = {"tree": _models(client)["large"]}
        with pytest.raises(RuntimeError, match="retrained"):
            _search(data, changed, tmp_path)
        next(tmp_path.iterdir()).write_bytes(b"incomplete")
        with pytest.raises(RuntimeError, match="retrained"):
            _search(data, models, tmp_path)
