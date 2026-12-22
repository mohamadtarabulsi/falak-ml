# SPDX-License-Identifier: SUL-1.0
"""Compiles deterministic neural forecasts to a single dynamic-batch graph."""

import copy

import numpy as np
import onnx
import torch
from torch import nn

from falak_ml.forecast import _neural_embedding
from falak_ml.forecast import _neural_likelihood as likelihood
from falak_ml.forecast._neural_backend import _inputs, _rollout


class _Graph(nn.Module):
    """Unrolls each forecast block with the original scaling and feedback."""

    def __init__(self, fitted, horizon):
        super().__init__()
        # Move a copy so export never changes the live model's device or mode.
        network = fitted._network  # pylint: disable=protected-access
        self.network = copy.deepcopy(network).cpu()
        self.recipe = fitted.recipe
        self.horizon = horizon
        self.autoregressive = isinstance(
            self.network, (likelihood.DeepAR, likelihood.WaveNet)
        )

    def _mask(self, targets, covariates):
        """Hides unreleased observations from every recursive block."""
        context = self.recipe.context
        if covariates is None:
            return targets.new_zeros(
                (targets.shape[0], context + self.horizon, 0)
            )
        observed, fixed = self.network.layout
        if not observed:
            return covariates
        end = covariates.shape[2] - fixed
        start = end - observed
        future = covariates[:, context:]
        masked = torch.cat(
            (
                future[:, :, :start],
                torch.zeros_like(future[:, :, start:end]),
                future[:, :, end:],
            ),
            dim=2,
        )
        return torch.cat((covariates[:, :context], masked), dim=1)

    def forward(self, targets, covariates=None):
        """Returns point and optional quantile tensors in original units."""
        size = self.recipe.context
        block = self.recipe.block_size
        covariates = self._mask(targets, covariates)
        predictions = []
        quantiles = []
        for start in range(0, self.horizon, self.recipe.roll):
            stop = start + size + block
            past, future, center, scale = _inputs(
                targets[:, -size:],
                covariates[:, start:stop],
                False,
                self.network.layout,
                self.autoregressive,
            )
            past, future = _neural_embedding.embed(self.network, past, future)
            if isinstance(self.network, likelihood.Likelihood):
                records = [] if self.recipe.likelihood == "quantile" else None
                value = self.network(past, future, scale, None, records)
                if records:
                    levels = torch.cat(records, dim=1)[:, : self.recipe.roll]
                    quantiles.append(
                        levels * scale[..., None] + center[..., None]
                    )
            else:
                value = self.network(past, future)
            point = center + scale * value[:, : self.recipe.roll]
            predictions.append(point)
            targets = torch.cat((targets, point), dim=1)
        result = torch.cat(predictions, dim=1)
        if quantiles:
            return result, torch.cat(quantiles, dim=1)
        return result


def _examples(graph, width, batch):
    """Builds local synthetic probes without advancing the user's RNG."""
    context = graph.recipe.context
    rng = np.random.default_rng(batch)
    targets = rng.normal(size=(batch, context))
    if batch == 3:
        targets[0] = 2.0
    if not width:
        return {"targets": targets}
    covariates = rng.normal(size=(batch, context + graph.horizon, width))
    if graph.recipe.static_embeddings is not None:
        layers = getattr(graph.network, "categories", None)
        if layers is None:
            layers = graph.network.static_tables.layers
        # Keep category indices constant within a series and in vocabulary.
        for idx, table in enumerate(layers, start=-len(layers)):
            covariates[..., idx] = (
                np.arange(batch)[:, None] % table.num_embeddings
            )
    return {"targets": targets, "covariates": covariates}


@torch.inference_mode()
def _verify(graph, width, session):
    """Checks both smaller and larger batches against the native forecaster."""
    context = graph.recipe.context
    for batch in (1, 3):
        inputs = _examples(graph, width, batch)
        known = inputs.get("covariates")
        if known is None:
            known = np.empty((batch, context + graph.horizon, 0))
        chunks = [] if graph.recipe.likelihood == "quantile" else None
        prediction = _rollout(
            graph.recipe,
            graph.network,
            torch.from_numpy(inputs["targets"]),
            torch.from_numpy(known),
            graph.horizon,
            collected=chunks,
        )
        expected = [prediction]
        if chunks:
            expected.append(torch.cat(chunks, dim=1).numpy())
        outputs = session.run(None, inputs)
        for result, reference in zip(outputs, expected, strict=True):
            if not np.isfinite(result).all():
                raise ValueError("Nonfinite ONNX validation predictions")
            np.testing.assert_allclose(
                result, reference, rtol=1e-4, atol=1e-5, equal_nan=False
            )


def compile_graph(fitted, horizon, width):
    """Returns a verified ONNX graph and a runtime parity check."""
    graph = _Graph(fitted, horizon).eval().requires_grad_(False)
    inputs = _examples(graph, width, 2)
    args = tuple(torch.from_numpy(value) for value in inputs.values())
    names = ["prediction"]
    if graph.recipe.likelihood == "quantile":
        names.append("quantiles")
    program = torch.onnx.export(
        graph,
        args,
        dynamo=True,
        verbose=False,
        external_data=False,
        input_names=list(inputs),
        output_names=names,
        dynamic_shapes=tuple({0: torch.export.Dim.DYNAMIC} for _ in args),
        opset_version=18,
    )
    proto = program.model_proto
    onnx.checker.check_model(proto)
    return proto, lambda session: _verify(graph, width, session)
