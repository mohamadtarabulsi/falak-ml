# SPDX-License-Identifier: SUL-1.0
"""Exercises real CPU collective training on a temporary two-rank group."""

import contextlib
import dataclasses
import datetime
import itertools
import json
import pathlib
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _frame():
    index = np.arange(26)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025", periods=len(index)),
            "y": np.sin(index / 4) + index / 5,
            "weight": index + 1,
        }
    )


def _recipe(**options):
    return forecast.neural(
        "dlinear",
        context=6,
        block_size=2,
        epochs=2,
        batch_size=4,
        accumulate_grad_batches=2,
        validation_windows=1,
        seed=72,
        **options,
    )


def _compare(serial, parallel, panel):
    np.testing.assert_allclose(
        serial.training.train_loss,
        parallel.training.train_loss,
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        serial.training.validation_mae,
        parallel.training.validation_mae,
        rtol=1e-5,
        atol=1e-6,
    )
    pd.testing.assert_frame_equal(
        serial.predict(panel, horizon=3),
        parallel.predict(panel, horizon=3),
        rtol=1e-5,
        atol=1e-6,
    )


def _exercises():
    panel = _frame()
    recipe = _recipe()
    options = forecast.TrainingOptions(distributed=True)
    # 17 training windows. The last update has no work on rank 1.
    serial = recipe.fit(panel, sample_weight="weight")
    parallel = recipe.fit(
        panel, sample_weight="weight", training_options=options
    )
    _compare(serial, parallel, panel)
    dataset = recipe.training_dataset(panel, sample_weight="weight")
    assert len(dataset) == 17
    repeated = recipe.fit_from_dataset(dataset, training_options=options)
    assert repeated.training == parallel.training
    pd.testing.assert_frame_equal(
        repeated.predict(panel, horizon=2),
        parallel.predict(panel, horizon=2),
        check_exact=True,
    )
    tuned = parallel.fine_tune(panel, training_options=options)
    _compare(parallel.fine_tune(panel), tuned, panel)
    # Every rank sees the same transform of the same past-only inputs.
    visits = panel.assign(visits=900 + np.cos(panel.index))
    serial = recipe.fit(visits, past=["visits"])
    parallel = recipe.fit(visits, past=["visits"], training_options=options)
    _compare(serial, parallel, visits)


def _stores(rank, folder):
    panel = _frame()
    recipe = _recipe(max_samples_per_ts=5)
    options = forecast.TrainingOptions(distributed=True)
    reads = []
    fail = False

    def read(key, start, end):
        assert key == "a"
        reads.append(start)
        if fail and rank and len(reads) > 5:
            raise RuntimeError("reader failure")
        return panel.iloc[start:end]

    def fit(settings, **checkpoints):
        reads.clear()
        return forecast.fit_from_store(
            recipe,
            forecast.series_windows(recipe, {"a": 24}, read),
            validation=[panel.iloc[-8:]],
            sample_weight="weight",
            validation_weight="weight",
            training_options=settings,
            **checkpoints,
        )

    # Only the oldest window differs. Comparing the first would miss this.
    panel.loc[12, "y"] += rank
    with pytest.raises(RuntimeError, match="mismatch"):
        fit(options)
    panel = _frame()
    fail = True
    with pytest.raises(
        RuntimeError, match="reader failure" if rank else "failed on rank"
    ):
        fit(options)

    fail = False
    serial = fit(None)
    assert len(reads) == 5 + recipe.epochs * 5
    parallel = fit(options)
    # After preflight, workers only load their own minibatch slices.
    assert len(reads) == 5 + recipe.epochs * (3 - rank)
    _compare(serial, parallel, panel)

    # An external fit can resume on a cluster from a single-worker epoch.
    path = folder / f"store-{rank}.npz"
    recipe = dataclasses.replace(recipe, epochs=1)
    fit(None, checkpoint=path)
    recipe = dataclasses.replace(recipe, epochs=2)
    recovered = fit(options, checkpoint=path, resume=True)
    assert len(reads) == 5 + 3 - rank
    _compare(serial, recovered, panel)
    with np.load(path, allow_pickle=False) as source:
        # Only rank zero replaces its local recovery checkpoint.
        assert json.loads(source["metadata"].item())["epochs"] == 2 - rank


def _recover(rank, folder):
    panel = _frame()
    recipe = _recipe(optimizer="adamw", lr_schedule="step", lr_period=1)
    options = forecast.TrainingOptions(distributed=True)
    path = folder / "recover.npz"
    best = folder / "best.npz"
    # The same call starts the fit and continues it, best file included.
    controls = dict(
        training_options=options,
        checkpoint=path,
        best_checkpoint=best,
        resume="auto",
    )
    first = dataclasses.replace(recipe, epochs=1)
    first.fit(panel, **controls)
    recovered = recipe.fit(panel, **controls)
    expected = recipe.fit(panel, training_options=options)
    assert recovered.training == expected.training
    for fitted in (recovered, forecast.load_neural(best)):
        pd.testing.assert_frame_equal(
            expected.predict(panel, horizon=2),
            fitted.predict(panel, horizon=2),
            check_exact=True,
        )

    # Rank zero cannot create this file a second time. Its error reaches
    # every peer before the group is reused for ordinary training.
    failure = RuntimeError if rank else FileExistsError
    with pytest.raises(failure, match="failed on rank" if rank else "best"):
        recipe.fit(panel, best_checkpoint=best, training_options=options)

    # Workers may read local copies, but even a single stale Adam moment
    # with otherwise identical model weights must prevent recovery.
    with np.load(path, allow_pickle=False) as source:
        arrays = dict(source)
    key = next(name for name in arrays if name.endswith(".exp_avg"))
    arrays[key] += rank
    local = folder / f"local-{rank}.npz"
    np.savez(local, **arrays)
    with pytest.raises(RuntimeError, match="mismatch"):
        recipe.fit(
            panel, checkpoint=local, resume=True, training_options=options
        )


def _failures(rank):
    panel = _frame()
    recipe = _recipe()
    options = forecast.TrainingOptions(distributed=True)
    with pytest.raises(RuntimeError, match="mismatch"):
        recipe.fit(panel.assign(y=panel.y + rank), training_options=options)
    with pytest.raises((ValueError, RuntimeError)) as error:
        recipe.fit(
            panel.drop(columns="y") if rank else panel, training_options=options
        )
    if not rank:
        assert "failed on rank" in str(error.value)
    # A worker fails during a forward pass while its peer computes gradients.
    fault = (
        mock.patch(
            "falak_ml.forecast._neural_backend._loss",
            side_effect=RuntimeError("local fault"),
        )
        if rank
        else contextlib.nullcontext()
    )
    with (
        fault,
        pytest.raises(
            RuntimeError, match="local fault" if rank else "failed on rank"
        ),
    ):
        recipe.fit(panel, training_options=options)


def _callbacks(rank, folder):
    panel = _frame()
    recipe = _recipe()
    options = forecast.TrainingOptions(distributed=True)
    path = folder / "progress.npz"
    # Only the process that writes the file needs the folder.
    own = folder / f"own-{rank}" / "state.npz"
    failure = RuntimeError if rank else FileNotFoundError
    with pytest.raises(failure, match="failed on rank" if rank else "folder"):
        recipe.fit(panel, training_options=options, checkpoint=own)
    if not rank:
        own.parent.mkdir()
    recipe.fit(panel, training_options=options, checkpoint=own)
    assert own.exists() == (not rank)
    events = []
    callbacks = [forecast.StopAtMAE(1_000), events.append]
    trained = recipe.fit(
        panel, callbacks=callbacks, training_options=options, checkpoint=path
    )
    assert trained.training.epochs_run == 1
    assert len(events) == (0 if rank else 1)
    if not rank:
        event = events[0]
        assert event.train_windows == 17
        assert event.minibatches == 5
        assert event.validation_mae == trained.training.validation_mae[0]
        assert event.train_loss == trained.training.train_loss[0]
    # An observer can live on rank zero alone and see just the new epoch.
    resumed = recipe.fit(
        panel,
        callbacks=[] if rank else [events.append],
        training_options=options,
        checkpoint=path,
        resume=True,
    )
    assert resumed.training.epochs_run == 2
    assert [event.epoch for event in events] == ([] if rank else [1, 2])

    def fail(_):
        raise OSError("log write failed")

    failure = RuntimeError if rank else OSError
    with pytest.raises(
        failure, match="failed on rank" if rank else "log write"
    ):
        recipe.fit(panel, callbacks=[fail], training_options=options)


def _time_limit(rank):
    """Each rank has its own clock, but all stop at the same update."""
    panel = _frame()
    recipe = _recipe()
    options = forecast.TrainingOptions(distributed=True)
    longer = dataclasses.replace(recipe, epochs=5)
    with mock.patch("falak_ml.forecast._neural_resume.time") as clock:
        # The clock ticks at the start and before each of the three updates
        # per epoch after the first one. That of rank one runs faster.
        clock.monotonic.side_effect = itertools.count(step=1 + 9 * rank)
        limited = longer.fit(panel, training_options=options, time_limit=4)
    assert limited.training.epochs_run == 2
    assert limited.training.stopped_by == "time_limit"
    pd.testing.assert_frame_equal(
        limited.predict(panel, horizon=2),
        recipe.fit(panel, training_options=options).predict(panel, horizon=2),
        check_exact=True,
    )
    with pytest.raises(RuntimeError, match="mismatch"):
        recipe.fit(
            panel, training_options=options, time_limit=60 if rank else None
        )


def _worker(rank, folder):
    warnings.simplefilter("error")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=(folder / "group").as_uri(),
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        _failures(rank)
        _stores(rank, folder)
        _recover(rank, folder)
        _callbacks(rank, folder)
        _time_limit(rank)
        _exercises()
    finally:
        dist.destroy_process_group()


def test_collective_training(tmp_path, monkeypatch):
    """Reruns match exactly, including after rank-local failures."""
    torch = pytest.importorskip("torch")
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available()
    ):
        pytest.skip("This PyTorch build does not provide Gloo")
    monkeypatch.syspath_prepend(
        str(pathlib.Path(__file__).resolve().parents[1])
    )
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2)


def test_distributed_options():
    """Distributed training is explicit and requires an initialized group."""
    pytest.importorskip("torch")
    with pytest.raises(TypeError, match="boolean"):
        forecast.TrainingOptions(distributed=1)
    with pytest.raises(ValueError, match="custom optimizer"):
        forecast.TrainingOptions(distributed=True, optimizer=print)
    with pytest.raises(RuntimeError, match="Initialize"):
        _recipe().fit(
            _frame(),
            training_options=forecast.TrainingOptions(distributed=True),
        )
    with pytest.raises(RuntimeError, match="Initialize"):
        forecast.fit_from_store(
            _recipe(),
            [],
            training_options=forecast.TrainingOptions(distributed=True),
        )
