# SPDX-License-Identifier: SUL-1.0
"""Checks learned compact static categorical variables on unequal histories."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_FIELDS = {
    "known": ["sale"],
    "static": ["area"],
    "categorical": ["store", "region"],
}


def _data(n=5):
    index = np.repeat(np.arange(n), 24)
    days = np.tile(np.arange(24), n)
    table = pd.DataFrame(
        {
            "unique_id": index.astype(str),
            "ds": pd.Timestamp("2025-01-01") + pd.to_timedelta(days, unit="D"),
            "y": 5 + (days + index) % 8,
            "area": 1 + index,
            "store": "store-" + pd.Series(index).astype(str),
            "region": np.where(index % 2, "north", "south"),
            "sale": days % 3,
            "known_at": "2024-12-01",
        }
    )
    return table[days >= index % 3].reset_index(drop=True)


def _recipe(name="gru", sizes="auto", **kwargs):
    pytest.importorskip("torch")
    return forecast.neural(
        name,
        context=6,
        block_size=3,
        epochs=2,
        hidden_size=8,
        static_embeddings=sizes,
        **kwargs,
    )


def _predict(model, data):
    future = model.future_frame(data, horizon=4).assign(
        sale=0, known_at="2024-12-01"
    )
    return model.predict(data, horizon=4, future=future)


@pytest.mark.parametrize("architecture", ["gru", "tft"])
def test_train_transfer_and_reload(architecture, tmp_path):
    """Every learned row takes a gradient, including code zero."""
    data = _data()
    recipe = _recipe(architecture, {"region": 1, "store": 4})
    checkpoint = tmp_path / "resume.npz"
    dataclasses.replace(recipe, epochs=1).fit(
        data, checkpoint=checkpoint, **_FIELDS
    )
    model = recipe.fit(data, checkpoint=checkpoint, resume=True, **_FIELDS)
    tuned = model.fine_tune(data, epochs=1)
    torch = pytest.importorskip("torch")

    def tables(trained):
        network = trained._network  # pylint: disable=protected-access
        return [
            layer.weight.detach().numpy().copy()
            for layer in network.modules()
            if isinstance(layer, torch.nn.Embedding)
            and layer.num_embeddings in (2, 5)
        ]

    weights = tables(model)
    assert [w.shape for w in weights] == [(5, 4), (2, 1)]
    for before, after in zip(weights, tables(tuned)):
        assert (before != after).any(axis=1).all()
    expected = _predict(model, data)
    assert np.isfinite(expected.prediction).all()
    path = tmp_path / "trained.npz"
    model.save(path)
    saved = forecast.load_neural(path)
    assert saved.recipe == recipe
    pd.testing.assert_frame_equal(expected, _predict(saved, data))
    changed = _predict(saved, data.assign(store="store-0"))
    assert not np.allclose(changed.prediction, expected.prediction)
    with pytest.raises(ValueError, match="unknown category"):
        _predict(saved, data.assign(store="new"))


@pytest.mark.parametrize("sizes", [True, {}, "guess", {"store": 0}])
def test_reject_bad_settings(sizes):
    with pytest.raises(ValueError):
        _recipe(sizes=sizes)


def test_require_exact_categorical_fields():
    data = _data()
    with pytest.raises(ValueError, match="static_embeddings"):
        _recipe(sizes={"store": 2}).fit(data, **_FIELDS)
    with pytest.raises(ValueError, match="static_embeddings"):
        _recipe().fit(data[["unique_id", "ds", "y"]])
    with pytest.raises(ValueError, match="static_embeddings"):
        _recipe("tft", categorical_embedding_sizes={"store": 1})


def test_many_stores_keep_only_one_input_column_each():
    """The raw window width stays fixed as the number of stores increases."""
    recipe = _recipe(max_samples_per_ts=1, batch_size=64)
    small = recipe.training_dataset(_data(), **_FIELDS)
    data = _data(128)
    large = recipe.training_dataset(data, **_FIELDS)
    for field in ("past_features", "future_features"):
        assert small[0][field].shape == large[0][field].shape
        assert len({int(large[i][field][0, -2]) for i in range(128)}) == 128
    model = recipe.fit_from_dataset(large)
    network = model._network  # pylint: disable=protected-access
    tables = network.static_tables.layers
    assert [tuple(t.weight.shape) for t in tables] == [(128, 24), (2, 1)]
    assert np.isfinite(_predict(model, data).prediction).all()


@pytest.mark.parametrize("name", ["tft", "gru", "deepar"])
def test_chronological_validation_and_distribution(name, tmp_path):
    data = _data()
    history = data[data.ds.dt.day <= 18]
    later = data[data.ds.dt.day > 18]
    recipe = _recipe(name, likelihood="gaussian", validation_windows=2)
    model = recipe.fit(history, validation_data=later, **_FIELDS)
    path = tmp_path / "trained.npz"
    model.save(path)
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(_predict(model, data), _predict(loaded, data))
    with pytest.raises(ValueError, match="unknown category|[Ss]tatic"):
        recipe.fit(
            history,
            validation_data=later.assign(store="unknown"),
            **_FIELDS,
        )


def test_portable_embeddings(tmp_path):
    """Exports real indexed covariates and exercises every code in a batch."""
    for module in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(module)
    data = _data()
    model = _recipe().fit(data, **_FIELDS)
    path = tmp_path / "model.onnx"
    forecast.export_onnx(model, path, horizon=4)
    portable = forecast.load_onnx(path)
    future = portable.future_frame(data).assign(sale=0, known_at="2024-12-01")
    actual = portable.predict(data, future=future)
    pd.testing.assert_frame_equal(
        actual, _predict(model, data), rtol=1e-4, atol=1e-5
    )
