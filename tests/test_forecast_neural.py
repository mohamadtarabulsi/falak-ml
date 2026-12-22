# SPDX-License-Identifier: SUL-1.0
"""Train, save and replay the native CPU networks on multiple series."""

import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import catalog


def _frame(size: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["store", "warehouse"], size),
            "ds": list(pd.date_range("2024", periods=size)) * 2,
            "y": np.r_[np.arange(size), 500 - np.arange(size)].astype(float),
        }
    )


@pytest.mark.parametrize("architecture", sorted(catalog.NEURAL_MODELS))
def test_training_and_checkpoint(architecture: str, tmp_path: pathlib.Path):
    """Learn opposite trends, including the partial second forecast block."""
    torch = pytest.importorskip("torch")
    data = _frame()
    state = torch.random.get_rng_state().clone()
    recipe = forecast.neural(
        architecture, context=10, block_size=3, epochs=40, calendar=False
    )
    trained = recipe.fit(data)
    path = tmp_path / "model.npz"
    trained.save(path)
    loaded = forecast.load_neural(path)
    assert torch.equal(state, torch.random.get_rng_state())
    assert loaded.cutoff == pd.Timestamp("2024-03-01") - pd.Timedelta(1, "ns")
    rows = forecast.predict(data, {"model": trained}, horizon=5)
    expected = np.r_[np.arange(60, 65), np.arange(440, 435, -1)]
    assert (
        np.abs(
            rows.sort_values(["unique_id", "ds"]).prediction - expected
        ).mean()
        < 1
    )
    for other in [loaded, recipe]:
        repeated = forecast.predict(data, {"model": other}, horizon=5)
        pd.testing.assert_frame_equal(rows, repeated)
    with pytest.raises(ValueError, match="training cutoff"):
        forecast.backtest(data, {"model": loaded}, horizon=1, windows=2)


@pytest.mark.parametrize("architecture", ["gru", "nlinear", "tft"])
@pytest.mark.parametrize("level", [0.0, 0.1, 1000.0])
def test_a_history_that_never_moved_stays_level(architecture, level):
    """Repeats the level of one series without changing the other."""
    pytest.importorskip("torch")
    data = _frame(20)
    model = forecast.neural(architecture, context=10, block_size=3, epochs=2)
    fitted = model.fit(data)
    before = fitted.predict(data, horizon=5).set_index("unique_id").prediction
    data.loc[data.unique_id == "warehouse", "y"] = level
    after = fitted.predict(data, horizon=5).set_index("unique_id").prediction
    assert (after["warehouse"] == level).all()
    np.testing.assert_allclose(after["store"], before["store"], rtol=1e-6)


def test_a_closed_store_can_open_again():
    """The network decides from the date on which its known flag changes."""
    pytest.importorskip("torch")
    data = _frame(40).assign(known_at="2023-01-01")
    day = data.groupby("unique_id").cumcount()
    data["open"] = (day % 20 < 10).astype(float)
    data["promo"] = (day % 3 == 0).astype(float)
    data["y"] *= data.open
    history, future = data[day < 40 - 5], data[day >= 40 - 5]
    model = forecast.neural("gru", context=5, block_size=5, epochs=2)
    fitted = model.fit(history, known=["open", "promo"])
    future = future.drop(columns="y")
    future["open"] = (day[future.index] >= 38).astype(float)
    rows = fitted.predict(history, horizon=5, future=future)
    for _, group in rows.groupby("unique_id"):
        assert (group.prediction.iloc[:3] == 0).all()
        assert (group.prediction.iloc[3:] != 0).all()


@pytest.mark.parametrize("name", sorted(catalog.NEURAL_MODELS))
def test_late_labels_and_known_features(name):
    """Bridge unpublished targets while respecting the real forecast origin."""
    pytest.importorskip("torch")
    data = _frame(40)
    data["event"] = data.ds.dt.day % 7
    data["known_at"] = "2023-12-25"
    data["available_at"] = data["ds"] + pd.Timedelta(3, unit="D")
    data.loc[data.ds >= "2024-02-07", "y"] = np.nan
    known = ["event"]
    recipe = forecast.model(name, epochs=2, block_size=2, hidden_size=11)
    trained = recipe.fit(data, known=known)
    assert trained.cutoff == pd.Timestamp("2024-02-06")
    rows = forecast.predict(data, {"m": trained}, known=known, horizon=3)
    assert len(rows) == 6
    assert rows.ds.min() == pd.Timestamp("2024-02-07")
    # Values in the three-period publication gap must be inaccessible.
    data.loc[data.ds.between("2024-02-04", "2024-02-06"), "y"] = -1e9
    repeated = forecast.predict(data, {"m": recipe}, known=known, horizon=3)
    pd.testing.assert_frame_equal(rows, repeated)
    with pytest.raises(ValueError, match="covariates"):
        forecast.predict(data, {"m": trained}, horizon=3)
    data.loc[data.ds == "2024-01-05", "known_at"] = "2024-02-07"
    with pytest.raises(ValueError, match="known_at"):
        recipe.fit(data, known=known)


def test_short_history_and_invalid_weights(tmp_path: pathlib.Path):
    """Reject incompatible files and histories with no full training block."""
    pytest.importorskip("torch")
    recipe = forecast.neural(epochs=1)
    with pytest.raises(ValueError, match="Training needs"):
        recipe.fit(_frame(14))
    model = recipe.fit(_frame())
    path = tmp_path / "data.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    key = next(key for key in arrays if key != "metadata")
    arrays[key].fill(np.nan)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="checkpoint"):
        forecast.load_neural(path)
    path.write_bytes(b"no archive")
    with pytest.raises(ValueError, match="checkpoint"):
        forecast.load_neural(path)


@pytest.mark.parametrize(
    "options",
    [
        {"architecture": "unlisted"},
        {"context": 0},
        {"block_size": -1},
        {"hidden_size": False},
        {"epochs": 1.2},
        {"batch_size": 0},
        {"learning_rate": float("nan")},
        {"seed": -1},
        {"calendar": 1},
    ],
)
def test_invalid_architecture_options(options):
    """Fail before any training or dependency import."""
    with pytest.raises(ValueError):
        forecast.neural(**options)


@pytest.mark.parametrize("architecture", ["patchtst", "tft", "transformer"])
def test_attention_keeps_first_forecasts_stable(architecture):
    """Extending a known schedule cannot change earlier lead predictions."""
    pytest.importorskip("torch")
    data = _frame(46)
    data["known_at"] = pd.Timestamp("2023-12-01")
    data["promo"] = (data.ds.dt.day % 3 == 0).astype(float)
    data.loc[data.ds >= "2024-02-10", "y"] = np.nan
    recipe = forecast.neural(architecture, context=13, block_size=6, epochs=2)
    trained = recipe.fit(data, known=["promo"])
    options = dict(models={"m": trained}, known=["promo"])
    first = forecast.predict(data, horizon=3, **options)
    data.loc[data.ds >= "2024-02-13", "promo"] += 1e5
    full = forecast.predict(data, horizon=6, **options)
    np.testing.assert_allclose(
        first.prediction, full[full.horizon <= 3].prediction, atol=1e-4
    )


@pytest.mark.parametrize("name", ["deepar", "wavenet", "simple_feedforward"])
def test_simulation_reproduces_paths_and_quantiles(name, tmp_path):
    """Use uneven chunks, partial blocks and opposing series."""
    torch = pytest.importorskip("torch")
    data = _frame()
    state = torch.random.get_rng_state().clone()
    recipe = forecast.neural(name, context=10, block_size=3, epochs=6)
    path = tmp_path / "model.npz"
    recipe.fit(data).save(path)
    loaded = forecast.load_neural(path)

    def run(model, quantiles=None, seed=42):
        sampler = forecast.neural_samples(
            model, num_samples=131, quantiles=quantiles, seed=seed
        )
        return forecast.probabilistic(data, {"net": sampler}, horizon=5)

    samples = run(recipe)
    assert torch.equal(state, torch.random.get_rng_state())
    pd.testing.assert_frame_equal(samples, run(loaded))
    assert not samples.equals(run(loaded, seed=17))
    assert len(samples) == 2 * 5 * 131
    groups = samples.groupby(["unique_id", "ds"])["prediction"]
    assert (groups.std() > 0).all()
    assert samples[samples.unique_id == "store"].prediction.max() < 200
    assert samples[samples.unique_id == "warehouse"].prediction.min() > 200
    expected = groups.quantile([0.1, 0.9])
    actual = run(loaded, [0.1, 0.9]).sort_values(
        ["unique_id", "ds", "quantile"]
    )
    np.testing.assert_allclose(actual.prediction, expected)
    with pytest.raises(ValueError, match="cutoff"):
        forecast.probabilistic(
            data, {"net": forecast.neural_samples(loaded)}, horizon=1, windows=2
        )


def test_invalid_sampler_settings():
    """Fail before fitting or importing an optional backend."""
    with pytest.raises(ValueError, match="deepar"):
        forecast.neural_samples("gru")
    with pytest.raises(ValueError, match="seed"):
        forecast.neural_samples(seed=True)
    with pytest.raises(ValueError, match="num_samples"):
        forecast.neural_samples(num_samples=0)
