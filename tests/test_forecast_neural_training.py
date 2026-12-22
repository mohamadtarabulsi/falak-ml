# SPDX-License-Identifier: SUL-1.0
"""Checks release-aware neural validation, device choice and resumption."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _frame() -> pd.DataFrame:
    """Creates a two-day gap before the first internal validation block."""
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 33),
            "ds": list(pd.date_range("2024-01-01", periods=33)) * 2,
            "y": np.r_[np.arange(33), 500 - np.arange(33)].astype(float),
            "known_at": pd.Timestamp("2023-12-01"),
        }
    )
    frame["event"] = frame.ds.dt.day % 4
    frame["available_at"] = frame.ds
    frame.loc[22, "available_at"] = pd.Timestamp("2024-01-25")
    frame.loc[frame.ds == "2024-02-02", "y"] = np.nan
    return frame


def _predict(data, model):
    return forecast.predict(data, {"net": model}, known=["event"], horizon=1)


@pytest.mark.parametrize("architecture", ["gru", "deepar"])
def test_validation_matches_frozen_prefix_backtest(architecture):
    """Check two rolling origins, delayed inputs and autoregressive scoring."""
    pytest.importorskip("torch")
    data = _frame()
    recipe = forecast.neural(
        architecture, context=8, block_size=4, validation_windows=2, epochs=1
    )
    trained = recipe.fit(data, known=["event"])
    prefix = dataclasses.replace(recipe, validation_windows=0).fit(
        data[data.ds < "2024-01-25"], known=["event"]
    )
    actual = forecast.backtest(
        data, {"net": prefix}, known=["event"], horizon=4, windows=2, step=4
    )
    assert trained.training.validation_mae == pytest.approx(
        [abs(actual.prediction - actual.actual).mean()]
    )
    # Neither the direct recipe nor fit may train on the delayed Jan 23 row.
    expected = _predict(data, prefix)
    for model in (trained, recipe):
        pd.testing.assert_frame_equal(_predict(data, model), expected)


def test_late_known_at_rejected_inside_recipe_and_fit():
    """Outer access to a schedule cannot grant access at earlier origins."""
    pytest.importorskip("torch")
    data = _frame()
    data.loc[data.ds == "2024-01-26", "known_at"] = pd.Timestamp("2024-01-25")
    recipe = forecast.neural(
        context=8, block_size=4, validation_windows=2, epochs=1
    )
    with pytest.raises(ValueError, match="known_at"):
        recipe.fit(data, known=["event"])
    with pytest.raises(ValueError, match="known_at"):
        _predict(data, recipe)


def test_early_stop_and_best_epoch(tmp_path):
    """Restore the best weights even when a resumed run exhausts patience."""
    pytest.importorskip("torch")
    path = tmp_path / "training.npz"
    data = _frame()
    # Reverse the trend during validation so later training can be worse.
    data.loc[data.ds.between("2024-01-25", "2024-02-01"), "y"] = 250.0
    recipe = forecast.neural(
        context=8,
        block_size=4,
        validation_windows=2,
        epochs=10,
        patience=2,
        min_delta=1e6,
        batch_size=8,
    )
    dataclasses.replace(recipe, epochs=2).fit(
        data, known=["event"], checkpoint=path
    )
    model = recipe.fit(data, known=["event"], checkpoint=path, resume=True)
    report = model.training
    assert report.epochs_run == len(report.validation_mae) == 3
    assert report.best_epoch == 1 + np.argmin(report.validation_mae)
    assert report.best_epoch < report.epochs_run
    expected = dataclasses.replace(recipe, epochs=report.best_epoch).fit(
        data, known=["event"]
    )
    pd.testing.assert_frame_equal(
        _predict(data, model), _predict(data, expected)
    )
    resumed = recipe.fit(data, known=["event"], checkpoint=path, resume=True)
    assert resumed.training == report


@pytest.mark.parametrize("windows", [0, 2])
def test_resume_matches_uninterrupted_training(windows, tmp_path):
    """Restoring Adam and shuffling state should reproduce the full CPU run."""
    torch = pytest.importorskip("torch")
    state = torch.random.get_rng_state().clone()
    path = tmp_path / "training.npz"
    data = _frame()
    recipe = forecast.neural(
        "nbeats",
        context=8,
        block_size=4,
        validation_windows=windows,
        epochs=4,
        batch_size=7,
    )
    expected = recipe.fit(data, known=["event"])
    dataclasses.replace(recipe, epochs=2).fit(
        data, known=["event"], checkpoint=path
    )
    actual = recipe.fit(data, known=["event"], checkpoint=path, resume=True)
    assert expected.training == actual.training
    pd.testing.assert_frame_equal(
        _predict(data, expected), _predict(data, actual), check_exact=True
    )
    assert torch.equal(state, torch.random.get_rng_state())
    saved = tmp_path / "model.npz"
    actual.save(saved)
    loaded = forecast.load_neural(saved)
    assert loaded.training is None
    pd.testing.assert_frame_equal(
        _predict(data, actual), _predict(data, loaded)
    )


def test_incompatible_training_checkpoint(tmp_path):
    """Refuse accidental replacement, edited inputs and corrupt archives."""
    pytest.importorskip("torch")
    data = _frame()
    recipe = forecast.neural(epochs=2, validation_windows=2)
    path = tmp_path / "training.npz"
    with pytest.raises(ValueError, match="resume"):
        recipe.fit(data, resume=True)
    recipe.fit(data, checkpoint=path)
    with pytest.raises(FileExistsError):
        recipe.fit(data, checkpoint=path)
    for changed in (
        data.assign(y=data.y + 1),
        data.assign(available_at=data.ds),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            recipe.fit(changed, checkpoint=path, resume=True)
    with pytest.raises(ValueError, match="checkpoint"):
        dataclasses.replace(recipe, epochs=1).fit(
            data, checkpoint=path, resume=True
        )
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays[next(key for key in arrays if key.startswith("last."))].fill(np.nan)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="checkpoint"):
        recipe.fit(data, checkpoint=path, resume=True)
    path.write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="checkpoint"):
        recipe.fit(data, checkpoint=path, resume=True)


def test_device_fallback(monkeypatch):
    """Auto chooses CPU on a host without a supported accelerator."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    recipe = forecast.neural(epochs=1, device="auto")
    assert recipe.fit(_frame()).training.device == "cpu"
    for name in ("cuda", "mps"):
        with pytest.raises(ValueError, match="unavailable"):
            dataclasses.replace(recipe, device=name).fit(_frame())


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_available_accelerator(device):
    """Exercise real training and prediction when hardware is available."""
    torch = pytest.importorskip("torch")
    backend = torch.cuda if device == "cuda" else torch.backends.mps
    if not backend.is_available():
        pytest.skip(f"{device} unavailable")
    model = forecast.neural(
        "mlp", epochs=2, validation_windows=2, device=device
    ).fit(_frame(), known=["event"])
    assert model.training.device == device
    assert np.isfinite(_predict(_frame(), model).prediction).all()


@pytest.mark.parametrize("windows", [8, 6])
def test_insufficient_training_history(windows):
    """Require at least one training example before the first held-out block."""
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="Training needs"):
        forecast.neural(block_size=4, validation_windows=windows).fit(_frame())


@pytest.mark.parametrize(
    "options",
    [
        {"device": "gpu"},
        {"validation_windows": -1},
        {"validation_windows": False},
        {"validation_windows": 2.5},
        {"patience": 1},
        {"patience": 0, "validation_windows": 2},
        {"min_delta": -0.01},
        {"min_delta": True},
        {"min_delta": np.inf},
        {"min_delta": 0.5},
    ],
)
def test_invalid_training_options(options):
    """Fail before importing PyTorch."""
    with pytest.raises(ValueError):
        forecast.neural(**options)
