# SPDX-License-Identifier: SUL-1.0
"""Interrupts neural training in several ways and continues from its files."""

import os
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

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
case.train(sys.argv[2], best_checkpoint=os.path.join(sys.argv[2], "best.npz"))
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


def train(folder, **options):
    """Fits the test model with a recovery file in this folder."""
    path = pathlib.Path(folder, "last.npz")
    return _recipe().fit(_panel(), checkpoint=path, **options)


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


@pytest.mark.parametrize(
    ("write", "files"),
    [
        # The first epoch writes last.npz and then best.npz.
        (2, {"last.npz"}),
        (3, {"best.npz", "last.npz"}),
    ],
)
def test_kill_during_a_write(write, files, tmp_path):
    """Both files stay complete and the next start removes the torn one."""
    pytest.importorskip("torch")
    _killed(tmp_path, write)
    names = {item.name for item in tmp_path.iterdir()}
    assert files < names
    assert len(names - files) == 1
    (tmp_path / "best.npz").unlink(missing_ok=True)
    best = tmp_path / "best.npz"
    resumed = train(tmp_path, resume=True, best_checkpoint=best)
    _same(resumed, _recipe().fit(_panel()))
    names = {item.name for item in tmp_path.iterdir()}
    assert names == {"best.npz", "last.npz"}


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


@pytest.mark.skipif(os.name == "nt", reason="Windows has no umask")
@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_files_follow_the_umask(mask, tmp_path):
    """Other accounts can read the files where the user allows that."""
    pytest.importorskip("torch")
    before = os.umask(mask)
    try:
        train(tmp_path, best_checkpoint=tmp_path / "best.npz")
    finally:
        os.umask(before)
    for name in ("best.npz", "last.npz"):
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o666 & ~mask
