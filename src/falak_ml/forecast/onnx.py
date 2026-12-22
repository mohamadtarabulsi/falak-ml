# SPDX-License-Identifier: SUL-1.0
"""Runs a fitted Falak neural forecast in ONNX Runtime without PyTorch."""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _neural_custom
from falak_ml.forecast import _neural_future
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _ragged
from falak_ml.forecast import _remote
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.neural import FittedNeural, _Neural, neural

_VERSION = 2
_METADATA = "falak_ml"


def _session(payload):
    """Uses the same execution provider during validation and deployment."""
    try:
        runtime = importlib.import_module("onnxruntime")
    except ImportError as error:
        raise ImportError(
            "Install onnxruntime to run ONNX forecasts"
        ) from error
    options = runtime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    try:
        return runtime.InferenceSession(
            payload, options, providers=["CPUExecutionProvider"]
        )
    except Exception as error:  # pylint: disable=broad-exception-caught
        # The runtime raises multiple provider-specific C++ exceptions.
        raise ValueError("Cannot open the ONNX graph on CPU") from error


def _width(fields, recipe):
    return len(fields.known) + 7 * recipe.calendar + sum(pooled.layout(fields))


def _signed_log(values, fields):
    """Prepares past and static inputs for a graph that does not scale them."""
    values = values.copy()
    fixed = values.shape[2] - pooled.layout(fields)[1]
    past = slice(fixed - 1 - len(fields.past), fixed - 1)
    for part in (past, slice(fixed, fixed + len(fields.static))):
        raw = values[:, :, part]
        values[:, :, part] = np.sign(raw) * np.log1p(np.abs(raw))
    return values


def _supported(recipe):
    if recipe.custom_encoder is not None or recipe.custom_decoder is not None:
        raise ValueError("ONNX export requires built-in Transformer blocks")
    if recipe.likelihood not in (None, "quantile", "gaussian"):
        raise ValueError("Export requires a point, Gaussian or quantile head")


def export_onnx(
    fitted: FittedNeural, path: str | os.PathLike[str], *, horizon: int
) -> None:
    """Writes one self-contained ONNX file after testing CPU inference.

    Args:
        fitted: A trained or reloaded Falak neural forecaster.
        path: Destination for the graph, weights and fitted feature schema.
        horizon: Number of leads to unroll, fixed for this artifact.

    Raises:
        ImportError: If the optional export dependencies are missing.
        ValueError: If the head, graph or parity checks fail.
    """
    if not isinstance(fitted, FittedNeural):
        raise TypeError("Provide a FittedNeural returned by fit or load_neural")
    horizon = _validation.positive(horizon, "horizon")
    _supported(fitted.recipe)
    width = _width(fitted.fields, fitted.recipe)
    later = _neural_future.rest(fitted.recipe, horizon)
    if width and later and _neural_future.reads_block(fitted.recipe):
        raise ValueError(
            f"{fitted.recipe.architecture} reads the inputs of a whole block. "
            f"Export horizon={horizon + later} and use its first {horizon} "
            "leads"
        )
    try:
        exporter = importlib.import_module("falak_ml.forecast._onnx_export")
        importlib.import_module("onnxscript")
    except ImportError as error:
        raise ImportError("Install falak-ml[onnx] to export") from error
    metadata = json.dumps(
        {
            "version": _VERSION,
            "recipe": dataclasses.asdict(fitted.recipe),
            "fields": dataclasses.asdict(fitted.fields),
            "freq": fitted.freq,
            "known": fitted.known,
            "cutoff": fitted.cutoff.isoformat(),
            "horizon": horizon,
        }
    )
    try:
        proto, verify = exporter.compile_graph(fitted, horizon, width)
        proto.metadata_props.add(key=_METADATA, value=metadata)
        payload = proto.SerializeToString()
        model = _restore(_session(payload))
        verify(model.session)
    except ImportError:
        raise
    except Exception as error:  # pylint: disable=broad-exception-caught
        # Normalize the different compiler and runtime error types for callers.
        raise ValueError(
            f"ONNX export failed for {fitted.recipe.architecture}: {error}"
        ) from error
    Path(path).write_bytes(payload)


@dataclasses.dataclass(frozen=True, eq=False)
class ONNXForecaster:
    """Fixed-horizon CPU predictor for batches of varying numbers of series."""

    recipe: _Neural
    fields: _ragged.Schema
    cutoff: pd.Timestamp
    horizon: int
    session: object = dataclasses.field(repr=False)
    _version: int = dataclasses.field(default=_VERSION, repr=False)

    def future_frame(self, history: DataSource) -> pd.DataFrame:
        """Lists all required future keys for histories with a common end."""
        keys = pooled.plan(self, history, self.horizon)[1]
        if keys.groupby("unique_id").size().max() != self.horizon:
            raise ValueError("ONNX requires matching series end dates")
        return keys

    def predict(
        self, history: DataSource, *, future: DataSource | None = None
    ) -> pd.DataFrame:
        """Forecasts values in original units from a common issue date."""
        return pooled.predict(self, history, self.horizon, future, self._infer)

    def predict_quantiles(
        self, history: DataSource, *, future: DataSource | None = None
    ) -> pd.DataFrame:
        """Returns the trained conditional quantiles with median feedback."""
        if self.recipe.quantile_levels is None:
            raise ValueError("Train with likelihood='quantile'")
        return pooled.predict(
            self, history, self.horizon, future, lambda g: self._infer(g, True)
        )

    def _infer(self, grid, quantiles=False):
        if grid.horizon != self.horizon:
            raise ValueError("ONNX requires matching series end dates")
        inputs = {"targets": grid.targets}
        if grid.known.shape[2]:
            # Files written before whole blocks were required stop earlier.
            known = grid.known[:, : self.recipe.context + self.horizon]
            if self._version == 1:
                known = _signed_log(known, self.fields)
            inputs["covariates"] = known
        output = "quantiles" if quantiles else "prediction"
        values = self.session.run([output], inputs)[0]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite ONNX predictions. Rescale inputs.")
        keys = grid.keys.copy()
        if quantiles:
            keys = _distributions.expand(
                keys, "quantile", np.asarray(self.recipe.quantile_levels)
            )
        keys["prediction"] = values.ravel()
        return keys


def _check(nodes, expected):
    """Checks the dynamic leading dimension and fixed trailing dimensions."""
    if [node.name for node in nodes] != list(expected):
        raise ValueError("Unexpected ONNX names")
    for node in nodes:
        if (
            node.type != "tensor(double)"
            or not node.shape
            or isinstance(node.shape[0], int)
            or node.shape[1:] != expected[node.name]
        ):
            raise ValueError("Unexpected ONNX tensor layout")


def _restore(session):
    try:
        raw = session.get_modelmeta().custom_metadata_map[_METADATA]
        meta = json.loads(raw)
        version = 1 if meta["version"] == 1 else _VERSION
        fields, cutoff = pooled.metadata(meta, version)
        recipe = neural(**_neural_custom.saved(meta["recipe"]))
        _supported(recipe)
        horizon = _validation.positive(meta["horizon"], "horizon")
        inputs = {"targets": [recipe.context]}
        width = _width(fields, recipe)
        if width:
            inputs["covariates"] = [recipe.context + horizon, width]
        outputs = {"prediction": [horizon]}
        if recipe.quantile_levels is not None:
            outputs["quantiles"] = [horizon, len(recipe.quantile_levels)]
        _check(session.get_inputs(), inputs)
        _check(session.get_outputs(), outputs)
    except (
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as error:
        raise ValueError("Invalid Falak ONNX metadata or schema") from error
    return ONNXForecaster(recipe, fields, cutoff, horizon, session, version)


@_remote.reads
def load_onnx(
    path: str | os.PathLike[str], *, sha256: str | None = None
) -> ONNXForecaster:
    """Loads a trusted Falak ONNX file with its release and feature checks."""
    return _restore(_session(Path(path).read_bytes()))
