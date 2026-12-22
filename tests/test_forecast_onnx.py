# SPDX-License-Identifier: SUL-1.0
"""Verifies portable neural forecasts in the real ONNX CPU runtime."""

import dataclasses
import json
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


@pytest.fixture(scope="module", name="data")
def _panel_data():
    """Three series with unequal training histories ending on the same day."""
    dates = pd.date_range("2024-01-01", periods=12)
    return pd.DataFrame(
        {
            "ds": [*dates, *dates[2:], *dates[1:]],
            "y": np.arange(33),
            "unique_id": ["a"] * 12 + ["b"] * 10 + ["c"] * 11,
            "school": ["high"] * 12 + ["middle"] * 10 + ["low"] * 11,
            "past": np.arange(33) % 4,
            "size": 9.0,
            "promo": np.arange(33) % 2,
            "known_at": "2023-12-20",
        }
    )


def _trained(data, likelihood=None):
    pytest.importorskip("torch")
    recipe = forecast.neural(
        "simple_feedforward" if likelihood else "nlinear",
        context=5,
        block_size=2,
        hidden_size=8,
        epochs=1,
        likelihood=likelihood,
        calendar=bool(likelihood),
    )
    if likelihood:
        return recipe.fit(
            data,
            categorical=["school"],
            past=["past"],
            known=["promo"],
            static=["size"],
        )
    return recipe.fit(data)


@pytest.fixture(scope="module", name="artifact")
def _exported_point(data, tmp_path_factory):
    """Exports a reloaded point model with no optional tensor inputs."""
    for module in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(module)
    directory = tmp_path_factory.mktemp("portable")
    path = directory / "point.onnx"
    checkpoint = directory / "weights.npz"
    _trained(data).save(checkpoint)
    model = forecast.load_neural(checkpoint)
    forecast.export_onnx(model, path, horizon=3)
    return model, path


def test_dynamic_batch(artifact, data):
    """The same graph handles one or several series and a partial block."""
    model, path = artifact
    portable = forecast.load_onnx(path)
    assert isinstance(portable, forecast.ONNXForecaster)
    assert portable.cutoff == model.cutoff
    assert portable.horizon == 3
    assert len(portable.session.get_inputs()) == 1
    for batch in (data.iloc[:12], data):
        pd.testing.assert_frame_equal(
            portable.predict(batch),
            model.predict(batch, horizon=3),
            rtol=1e-4,
            atol=1e-5,
        )
    with pytest.raises(ValueError, match="likelihood"):
        portable.predict_quantiles(data)
    with pytest.raises(ValueError, match="training cutoff"):
        portable.predict(data[data.ds < "2024-01-10"])
    with pytest.raises(ValueError, match="matching series end"):
        portable.future_frame(data.iloc[:-1])
    with pytest.raises(ValueError, match="matching series end"):
        portable.predict(data.iloc[:-1])


def test_covariates_and_quantiles(data, tmp_path):
    """Compares every lead and quantile using all four covariate roles."""
    for module in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(module)
    model = _trained(data, "quantile")
    path = tmp_path / "forecast.onnx"
    forecast.export_onnx(model, path, horizon=3)
    portable = forecast.load_onnx(path)
    for batch in (data.iloc[:12], data):
        future = portable.future_frame(batch).assign(
            promo=1, known_at="2024-01-12"
        )
        for method in ("predict", "predict_quantiles"):
            reference = getattr(model, method)(batch, future=future, horizon=3)
            rows = getattr(portable, method)(batch, future=future)
            pd.testing.assert_frame_equal(rows, reference, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="known_at"):
        portable.predict(data, future=future.assign(known_at="2024-01-13"))
    with pytest.raises(ValueError, match="unknown category"):
        portable.predict(data.assign(school="other"), future=future)


def test_metadata(artifact, tmp_path):
    """Rejects graphs missing the schema or disagreeing with the metadata."""
    onnx = pytest.importorskip("onnx")
    graph = onnx.load(artifact[1])
    path = tmp_path / "corrupt.onnx"
    entry = next(p for p in graph.metadata_props if p.key == "falak_ml")
    entry.value = json.dumps(dict(json.loads(entry.value), horizon=4))
    onnx.save(graph, path)
    with pytest.raises(ValueError, match="metadata"):
        forecast.load_onnx(path)
    del graph.metadata_props[:]
    onnx.save(graph, path)
    with pytest.raises(ValueError, match="metadata"):
        forecast.load_onnx(path)


def test_a_network_that_reads_the_whole_block(data, tmp_path, monkeypatch):
    # pylint: disable=import-outside-toplevel
    """The horizon ends with a block, except in files that exist already."""
    for module in ("torch", "onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(module)
    from falak_ml.forecast import _neural_future

    recipe = forecast.neural(
        "tsmixer", conditional=True, context=5, block_size=4, epochs=1
    )
    model = recipe.fit(data[["unique_id", "ds", "y"]])
    path = tmp_path / "whole.onnx"
    with pytest.raises(ValueError, match="horizon=8 and use its first 6"):
        forecast.export_onnx(model, path, horizon=6)
    history = data[["unique_id", "ds", "y"]]
    forecast.export_onnx(model, path, horizon=4)
    pd.testing.assert_frame_equal(
        forecast.load_onnx(path).predict(history),
        model.predict(history, horizon=4),
        rtol=1e-4,
    )
    with monkeypatch.context() as patch:
        # Files of earlier versions fill the rest of the block with zeros.
        patch.setattr(_neural_future, "reads_block", lambda recipe: False)
        forecast.export_onnx(model, path, horizon=3)
        padded = model.predict(history, horizon=3)
    result = forecast.load_onnx(path).predict(history)
    pd.testing.assert_frame_equal(result, padded, rtol=1e-4)
    whole = model.predict(history, horizon=3)
    assert not np.allclose(result.prediction, whole.prediction)


def test_invalid_export(data, tmp_path, monkeypatch):
    """Rejects invalid requests without changing the destination file."""
    path = tmp_path / "existing.onnx"
    path.write_bytes(b"existing")
    with pytest.raises(TypeError, match="FittedNeural"):
        forecast.export_onnx(forecast.neural(), path, horizon=1)
    model = _trained(data)
    with pytest.raises(ValueError, match="horizon"):
        forecast.export_onnx(model, path, horizon=0)
    with pytest.raises(ValueError, match="point, Gaussian or quantile"):
        forecast.export_onnx(_trained(data, "laplace"), path, horizon=1)
    monkeypatch.setitem(sys.modules, "onnxscript", None)
    with pytest.raises(ImportError, match="Install"):
        forecast.export_onnx(model, path, horizon=1)
    assert path.read_bytes() == b"existing"


def test_runtime_errors(tmp_path, monkeypatch):
    """Provides actionable diagnostics for invalid files or missing runtimes."""
    path = tmp_path / "invalid.onnx"
    path.write_bytes(b"invalid")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match="Install onnxruntime"):
        forecast.load_onnx(path)
    monkeypatch.undo()
    pytest.importorskip("onnxruntime")
    with pytest.raises(ValueError, match="Cannot open"):
        forecast.load_onnx(path)


def test_nonfinite_predictions(artifact, data):
    """Rejects numeric overflow instead of producing invalid forecasts."""

    class Nonfinite:
        def run(self, outputs, feeds):
            del outputs, feeds
            return [np.full((3, 3), np.inf)]

    model = forecast.load_onnx(artifact[1])
    invalid = dataclasses.replace(model, session=Nonfinite())
    with pytest.raises(ValueError, match="Nonfinite"):
        invalid.predict(data)
