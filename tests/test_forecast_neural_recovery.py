# SPDX-License-Identifier: SUL-1.0
"""Interrupts neural training in several ways and continues from its files."""

import errno
import functools
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

# What earlier versions stored for _steps() and _recipe(patience=3).
_OLD_SIGNATURE = (
    "f9fb811a9f477a311112863257e3ad382329ad865dd408ab19f50e6a474d7e84"
)

# Ends the process in the middle of the write with this number, as a kill
# would. No cleanup code of the library runs.
_CHILD = """
import os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import test_forecast_neural_recovery as case
write, left = np.savez, [int(sys.argv[3])]
def savez(stream, **arrays):
    left[0] -= 1
    if left[0]:
        return write(stream, **arrays)
    write(stream, **dict(list(arrays.items())[:3]))
    getattr(stream, "flush", int)()
    os._exit(9)
np.savez = savez
case.train(sys.argv[2])
"""


def _panel():
    index = np.arange(40)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025", periods=len(index)),
            "y": np.sin(index / 3) + index / 9,
        }
    )


def _steps():
    """Data without rounding, so that its digest is the same everywhere."""
    return _panel().assign(y=np.arange(40) % 7 / 8)


def _recipe(**options):
    settings = {
        "context": 6,
        "block_size": 2,
        "hidden_size": 8,
        "epochs": 4,
        "batch_size": 8,
        "dropout": 0.2,
        "validation_windows": 2,
        "seed": 5,
    }
    return forecast.neural("mlp", **(settings | options))


def train(folder):
    """Starts the fit in this folder or continues it, as one script would."""
    folder = pathlib.Path(folder)
    return _recipe().fit(
        _panel(),
        checkpoint=folder / "last.npz",
        best_checkpoint=folder / "best.npz",
        resume="auto",
    )


def _killed(folder, write):
    """Trains in another process that dies during this write."""
    tests = str(pathlib.Path(__file__).parent)
    command = [sys.executable, "-c", _CHILD, tests, str(folder), str(write)]
    result = subprocess.run(command, capture_output=True, check=False)
    assert result.returncode == 9, result.stderr.decode()


def _same(first, second):
    assert first.training == second.training
    pd.testing.assert_frame_equal(
        first.predict(_panel(), horizon=3),
        second.predict(_panel(), horizon=3),
        check_exact=True,
    )


def test_the_same_script_survives_kills(tmp_path):
    """Files stay complete and each new start removes the torn one."""
    pytest.importorskip("torch")
    # An epoch writes last.npz and then best.npz if it was the best so far.
    # A resumed fit starts by writing best.npz.
    for write, files in (
        (2, {"last.npz"}),
        (2, {"best.npz", "last.npz"}),
    ):
        _killed(tmp_path, write)
        names = {item.name for item in tmp_path.iterdir()}
        assert files < names
        assert len(names - files) == 1
        torn = tmp_path / (names - files).pop()
        os.utime(torn, (0, torn.stat().st_mtime - 90))
    finished = train(tmp_path)
    _same(finished, _recipe().fit(_panel()))
    names = {item.name for item in tmp_path.iterdir()}
    assert names == {"best.npz", "last.npz"}
    loaded = forecast.load_neural(tmp_path / "best.npz")
    pd.testing.assert_frame_equal(
        loaded.predict(_panel(), horizon=3),
        finished.predict(_panel(), horizon=3),
        check_exact=True,
    )


def test_resume_needs_a_file_unless_automatic(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "last.npz"
    for value in ("yes", 1, None):
        with pytest.raises(ValueError, match="resume must be True, False or"):
            _recipe().fit(_panel(), checkpoint=path, resume=value)
    with pytest.raises(ValueError, match="resume needs a checkpoint path"):
        _recipe().fit(_panel(), resume="auto")
    with pytest.raises(FileNotFoundError, match="last.npz. With resume='auto'"):
        _recipe().fit(_panel(), checkpoint=path, resume=True)
    train(tmp_path)
    with pytest.raises(FileExistsError, match="last.npz exists. Use resume="):
        _recipe().fit(_panel(), checkpoint=path)


def test_best_checkpoint_of_another_fit_is_kept(tmp_path):
    """Resuming replaces only the file that this fit wrote."""
    pytest.importorskip("torch")
    paths = {
        "checkpoint": tmp_path / "last.npz",
        "best_checkpoint": tmp_path / "best.npz",
    }
    other = _recipe(epochs=1, hidden_size=4).fit(_panel())
    other.save(paths["best_checkpoint"])
    for content in (paths["best_checkpoint"].read_bytes(), b"notes"):
        paths["best_checkpoint"].write_bytes(content)
        with pytest.raises(FileExistsError, match="new best_checkpoint"):
            _recipe().fit(_panel(), **paths, resume="auto")
        _recipe(epochs=1).fit(_panel(), checkpoint=paths["checkpoint"])
        with pytest.raises(FileExistsError, match="doesn't come from this fit"):
            _recipe().fit(_panel(), **paths, resume="auto")
        assert paths["best_checkpoint"].read_bytes() == content
        paths["checkpoint"].unlink()


@pytest.mark.parametrize("change", ["values", "optimizer", "nothing"])
def test_best_checkpoint_tells_equal_recipes_apart(change, tmp_path):
    """The same recipe and dates can still belong to two fits."""
    torch = pytest.importorskip("torch")
    best = tmp_path / "best.npz"
    _recipe().fit(
        _panel(), checkpoint=tmp_path / "other.npz", best_checkpoint=best
    )
    content = best.read_bytes()
    data, mine = _panel(), {"checkpoint": tmp_path / "last.npz"}
    if change == "values":
        data["y"] *= 2
    elif change == "optimizer":
        solver = functools.partial(torch.optim.SGD, momentum=0.5)
        mine["training_options"] = forecast.TrainingOptions(optimizer=solver)
    _recipe(epochs=1).fit(data, **mine)
    resume = {"best_checkpoint": best, "resume": True}
    if change == "nothing":
        # Patience and the number of epochs may change.
        _recipe(epochs=5, patience=5).fit(data, **mine, **resume)
        assert best.read_bytes() != content
        return
    with pytest.raises(FileExistsError, match="doesn't come from this fit"):
        _recipe().fit(data, **mine, **resume)
    assert best.read_bytes() == content


def test_best_checkpoint_of_an_earlier_version_is_replaced(tmp_path):
    """Those files don't name their fit, so the recipe decides."""
    pytest.importorskip("torch")
    paths = {
        "checkpoint": tmp_path / "last.npz",
        "best_checkpoint": tmp_path / "best.npz",
    }
    first = _recipe(epochs=1).fit(_panel(), **paths)
    first.save(paths["best_checkpoint"])
    finished = _recipe().fit(_panel(), **paths, resume=True)
    pd.testing.assert_frame_equal(
        forecast.load_neural(paths["best_checkpoint"]).predict(
            _panel(), horizon=3
        ),
        finished.predict(_panel(), horizon=3),
    )


@pytest.mark.parametrize("argument", ["checkpoint", "best_checkpoint"])
@pytest.mark.parametrize("kind", ["one", "joint"])
def test_missing_folder(argument, kind, monkeypatch, tmp_path):
    """Says so before the first update and names the argument."""
    torch = pytest.importorskip("torch")

    def step(*args, **kwargs):
        raise AssertionError("trained before checking the folder")

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    recipe, data = _recipe(), _panel()
    if kind == "joint":
        if argument == "best_checkpoint":
            pytest.skip("joint_neural has no best_checkpoint")
        recipe = forecast.joint_neural("mlp", context=6, epochs=1)
        data = pd.concat([data, data.assign(unique_id="b")])
    path = tmp_path / "missing" / "a.npz"
    with pytest.raises(FileNotFoundError, match=f" {argument} .*folder"):
        recipe.fit(data, **{argument: path})


def test_file_that_another_process_writes_stays(tmp_path):
    """Two starts of one script must not take each other's files away."""
    pytest.importorskip("torch")
    busy = tmp_path / "last.npz.0123abcd.partial"
    busy.touch()
    train(tmp_path)
    assert busy.exists()


def test_finished_fit_opens_where_nothing_can_be_written(tmp_path, monkeypatch):
    """A colleague can read the model of a shared, finished checkpoint."""
    pytest.importorskip("torch")
    path = tmp_path / "last.npz"
    finished = _recipe().fit(_panel(), checkpoint=path)

    def touch(self):
        raise PermissionError(errno.EACCES, "Permission denied", str(self))

    monkeypatch.setattr(pathlib.Path, "touch", touch)
    _same(_recipe().fit(_panel(), checkpoint=path, resume=True), finished)
    with pytest.raises(PermissionError, match="denied. Choose another path"):
        _recipe(epochs=5).fit(_panel(), checkpoint=path, resume=True)


@pytest.mark.skipif(os.name == "nt", reason="Windows has no umask")
@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_files_follow_the_umask(mask, tmp_path):
    """Other accounts can read the files where the user allows that."""
    pytest.importorskip("torch")
    before = os.umask(mask)
    try:
        train(tmp_path)
    finally:
        os.umask(before)
    for name in ("best.npz", "last.npz"):
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o666 & ~mask


@pytest.mark.parametrize(
    ("settings", "change", "message"),
    [
        (
            {"learning_rate": 0.02, "optimizer": "adamw"},
            None,
            r"Changed: learning_rate \(0.003 before, 0.02 now\); "
            r"optimizer \(default before, adamw now\)\. Repeat",
        ),
        ({"epochs": 1}, None, r"epochs \(2 already trained, 1 now\)"),
        (
            {},
            lambda data: data.iloc[1:],
            r"Changed: the data \(40 rows to 2025-02-09 before, "
            r"39 rows to 2025-02-09 now\)",
        ),
        ({}, lambda data: data.assign(y=data.y + 1), "Changed: values, w"),
        (
            {},
            lambda data: data.assign(ds=data.ds + pd.Timedelta(1, "D")),
            r"40 rows to 2025-02-10 now\)",
        ),
    ],
)
def test_refused_resume_names_the_change(settings, change, message, tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "last.npz"
    _recipe(epochs=2).fit(_panel(), checkpoint=path)
    before = path.read_bytes()
    data = _panel() if change is None else change(_panel())
    with pytest.raises(ValueError, match=message):
        _recipe(**settings).fit(data, checkpoint=path, resume=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("before", "now", "message"),
    [
        ({}, {"static": ["shop"]}, r"use \(now with shop\)\. Repeat"),
        ({"past": ["price"]}, {}, r"use \(now without price\)\. Repeat"),
        (
            {"past": ["price"]},
            {"static": ["price"]},
            "Changed: the frequency, the role of a column",
        ),
    ],
)
def test_changed_columns_are_named(before, now, message, tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "last.npz"
    data = _panel().assign(shop=1.0, price=2.0)
    _recipe(epochs=2).fit(data, checkpoint=path, **before)
    with pytest.raises(ValueError, match=message):
        _recipe().fit(data, checkpoint=path, resume=True, **now)


def test_checkpoint_of_the_previous_version(tmp_path):
    """Continues it exactly, or says that it can't name the difference."""
    pytest.importorskip("torch")
    path = tmp_path / "last.npz"
    recipe = _recipe(patience=3)
    stop = [lambda event: event.epoch < 2]
    recipe.fit(_steps(), checkpoint=path, callbacks=stop)
    with np.load(path, allow_pickle=False) as arrays:
        state = dict(arrays)
    metadata = json.loads(state["metadata"].item())
    assert metadata["signature"] == _OLD_SIGNATURE
    kept = ("version", "signature", "epochs", "scores", "losses", "parameters")
    state["metadata"] = json.dumps({key: metadata[key] for key in kept})
    np.savez(path, **state)
    with pytest.raises(ValueError, match="older file can't say which"):
        _recipe(patience=4).fit(_steps(), checkpoint=path, resume=True)
    options = forecast.TrainingOptions(loss=lambda y, truth: (y - truth) ** 2)
    with pytest.raises(ValueError, match="older file can't say which"):
        recipe.fit(
            _steps(), checkpoint=path, resume=True, training_options=options
        )
    resumed = recipe.fit(_steps(), checkpoint=path, resume=True)
    _same(resumed, recipe.fit(_steps()))


def test_damaged_checkpoint_is_not_blamed_on_the_inputs(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "last.npz"
    path.write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="not a complete training checkpoint"):
        _recipe().fit(_panel(), checkpoint=path, resume=True)
    _recipe(epochs=1).fit(_panel()).save(path)
    with pytest.raises(ValueError, match="not a complete training checkpoint"):
        _recipe().fit(_panel(), checkpoint=path, resume=True)


@pytest.mark.parametrize(
    ("stopping", "epochs"),
    [({"patience": 3, "min_delta": 1e6}, 4), ({}, 6)],
)
def test_more_patience_continues_a_stopped_fit(stopping, epochs, tmp_path):
    """The result is that of one fit which had the later rule at once."""
    pytest.importorskip("torch")
    path = tmp_path / "last.npz"
    first = _recipe(epochs=6, patience=1, min_delta=1e6)
    assert first.fit(_panel(), checkpoint=path).training.epochs_run == 2
    longer = _recipe(epochs=6, **stopping)
    resumed = longer.fit(_panel(), checkpoint=path, resume=True)
    assert resumed.training.epochs_run == epochs
    _same(resumed, longer.fit(_panel()))


def test_a_plateau_depends_on_min_delta(tmp_path):
    """There it decides about the learning rate, so it can't change."""
    pytest.importorskip("torch")
    path = tmp_path / "last.npz"
    options = {"lr_schedule": "plateau", "lr_period": 1}
    _recipe(epochs=2, min_delta=0.1, **options).fit(_panel(), checkpoint=path)
    with pytest.raises(ValueError, match=r"Changed: min_delta \(0.1 before"):
        _recipe(**options).fit(_panel(), checkpoint=path, resume=True)
