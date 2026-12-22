# SPDX-License-Identifier: SUL-1.0
"""Constructs neural architectures and resolves the training device."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch
from torch import nn

from falak_ml.forecast import _neural_attention as attention
from falak_ml.forecast import _neural_blocks as blocks
from falak_ml.forecast import _neural_recurrent
from falak_ml.forecast import _neural_categories as compact
from falak_ml.forecast import _neural_tide
from falak_ml.forecast import _neural_tsmixer
from falak_ml.forecast import _neural_dropout
from falak_ml.forecast import _neural_revin
from falak_ml.forecast import _neural_embedding
from falak_ml.forecast import _neural_likelihood as likelihood

if TYPE_CHECKING:
    from falak_ml.forecast.neural import _Neural


def make(
    recipe: _Neural, covariates: int, categories=(), layout=(0, 0)
) -> nn.Module:
    """Builds the same architecture for training and weight validation."""
    dimensions = compact.dimensions(recipe, categories)
    if not dimensions or recipe.architecture == "tft":
        return _base(
            recipe, covariates, categories, dimensions, layout, covariates
        )
    expanded = covariates + sum(width - 1 for _, width in dimensions)
    model = _base(recipe, expanded, categories, (), layout, covariates)
    model.static_tables = _neural_embedding.Tables(dimensions)
    return model


def _base(recipe, covariates, categories, dimensions, layout, original):
    networks = {
        "tft": attention.Fusion,
        "transformer": attention.Transformer,
        "patchtst": attention.PatchTransformer,
        "simple_feedforward": likelihood.FeedForward,
        "ar_gru": likelihood.DeepAR,
        "ar_rnn": likelihood.DeepAR,
        "nbeats_interpretable": blocks.Interpretable,
        "deepar": likelihood.DeepAR,
        "wavenet": likelihood.WaveNet,
        "dlinear": blocks.Linear,
        "nlinear": blocks.Linear,
        "tide": blocks.DenseEncoder,
        "tsmixer": blocks.Mixer,
        "nbeats": blocks.ResidualStacks,
        "nhits": blocks.ResidualStacks,
    }
    constructor = networks.get(
        recipe.architecture, _neural_recurrent.choose(recipe)
    )
    wrap = recipe.likelihood and not issubclass(
        constructor, likelihood.Likelihood
    )
    if recipe.tide is not None:
        constructor = functools.partial(
            _neural_tide.TiDE, layout=layout, original=original
        )
    if recipe.conditional:
        constructor = functools.partial(
            _neural_tsmixer.ConditionalMixer, layout=layout, original=original
        )
    if recipe.categorical_embedding_sizes:
        widths = dict(recipe.categorical_embedding_sizes)
        if widths.keys() != {key for key, _ in categories}:
            raise ValueError(
                "categorical_embedding_sizes must match categorical fields"
            )
        dimensions = tuple((size, widths[key]) for key, size in categories)
    if dimensions:
        constructor = functools.partial(constructor, categories=dimensions)
    if wrap:
        if recipe.likelihood == "quantile":
            return likelihood.Quantile(
                recipe,
                _neural_revin.wrap(recipe, constructor(recipe, covariates + 1)),
            )
        return likelihood.Parametric(recipe, constructor, covariates)
    if recipe.conditional:
        return _neural_revin.wrap(recipe, constructor(recipe, covariates))
    network = _neural_dropout.attach(
        constructor(recipe, covariates), recipe.dropout
    )
    return _neural_revin.wrap(recipe, network)


def device(requested: str) -> str:
    """Resolves the requested training device before moving any parameters."""
    if requested == "cpu":
        return requested
    for name, backend in (("cuda", torch.cuda), ("mps", torch.backends.mps)):
        if requested in {"auto", name} and backend.is_available():
            return name
    if requested == "auto":
        return "cpu"
    raise ValueError(f"Requested device {requested} is unavailable")
