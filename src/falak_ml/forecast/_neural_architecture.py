# SPDX-License-Identifier: SUL-1.0
"""Checks architecture options before fitting or loading network weights."""

from collections import abc
import numbers

import numpy as np

from falak_ml.forecast import _neural_multirate
from falak_ml.forecast import _validation

_DIRECT = ("rnn", "gru", "lstm")
_RECURRENT = (*_DIRECT, "ar_rnn", "ar_gru", "deepar")
FEED = ("relu", "gelu", "glu", "bilinear", "reglu", "geglu", "swiglu")

Schedule = abc.Sequence[int] | abc.Sequence[abc.Sequence[int]]


def resolutions(recipe):
    """Yields pool widths and backcast and forecast factors, then width."""
    if recipe.architecture == "nbeats":
        for width in stack_widths(recipe):
            for _ in range(recipe.num_blocks or 1):
                yield 1, 1, 1, width
        return
    yield from _neural_multirate.resolutions(recipe)


def beats_kind(architecture, generic):
    """Normalizes the N-BEATS switch to a stable saved architecture."""
    if generic is None:
        return architecture
    if architecture not in ("nbeats", "nbeats_interpretable"):
        raise ValueError("generic_architecture requires nbeats")
    if not isinstance(generic, bool) or (generic and architecture != "nbeats"):
        raise ValueError("Invalid generic_architecture for this architecture")
    return "nbeats" if generic else "nbeats_interpretable"


def _widths(values):
    """Preserves a shared width or the individual stack widths."""
    if values is None:
        return None
    if isinstance(values, (tuple, list)):
        if not 1 <= len(values) <= 64:
            raise ValueError("layer_widths must specify 1 to 64 widths")
        return tuple(_validation.positive(v, "layer_widths") for v in values)
    return _validation.positive(values, "layer_widths")


def block_counts(
    architecture, context, stacks, blocks, degree, harmonics, widths, rates
):
    """Checks residual block counts, Fourier limits and trend basis degree."""
    if architecture == "tsmixer":
        if any(v is not None for v in (stacks, degree, harmonics, widths)):
            raise ValueError(
                "TSMixer accepts num_blocks only among N-BEATS settings"
            )
        return None, _depth(blocks, "num_blocks"), None, None, None
    if architecture == "nhits":
        if any(v is not None for v in (stacks, blocks, degree, harmonics)):
            raise ValueError("N-HiTS uses schedules instead of N-BEATS options")
        widths = _widths(widths)
        count = _neural_multirate.count_blocks(*rates[:2])
        if isinstance(widths, tuple) and len(widths) != count:
            raise ValueError("layer_widths requires one width per N-HiTS block")
        return None, None, None, None, widths
    if architecture not in ("nbeats", "nbeats_interpretable"):
        if any(
            v is not None for v in (stacks, blocks, degree, harmonics, widths)
        ):
            raise ValueError(
                "N-BEATS options require nbeats or nbeats_interpretable"
            )
        return (None,) * 5
    widths = _widths(widths)
    count = len(widths) if isinstance(widths, tuple) else None
    if stacks is not None:
        stacks = _validation.positive(stacks, "num_stacks")
    if blocks is not None:
        blocks = _validation.positive(blocks, "num_blocks")
    if architecture == "nbeats":
        if degree is not None or harmonics is not None:
            raise ValueError("Basis controls require nbeats_interpretable")
        size = stacks or count or 3
    else:
        if stacks not in (None, 2):
            raise ValueError("Interpretable N-BEATS uses two stacks")
        size = 2
        if degree is not None:
            if (
                isinstance(degree, bool)
                or not isinstance(degree, numbers.Integral)
                or not 0 <= degree <= 16
            ):
                raise ValueError(
                    "trend_polynomial_degree must be an integer from 0 to 16"
                )
            degree = int(degree)
        if harmonics is not None:
            harmonics = _validation.positive(harmonics, "num_harmonics")
            if harmonics > context // 2:
                raise ValueError("num_harmonics cannot exceed half the context")
    if count and count != size:
        raise ValueError("layer_widths must specify one width per stack")
    if (blocks or 1) * size > 64:
        raise ValueError("N-BEATS supports up to 64 blocks")
    return stacks, blocks, degree, harmonics, widths


def depth(architecture, layers):
    """Validates stack depth and the number of layers per residual block."""
    if architecture in _RECURRENT:
        return _depth(layers, "num_layers")
    if layers is None:
        return None
    if architecture not in ("nbeats", "nbeats_interpretable", "nhits", "tcn"):
        raise ValueError(
            "num_layers requires N-BEATS, N-HiTS, TCN or recurrent models"
        )
    layers = _validation.positive(layers, "num_layers")
    if layers > 64:
        raise ValueError("num_layers cannot exceed 64")
    return layers


def stack_widths(recipe):
    """Returns one hidden width per generic or interpretable stack."""
    if isinstance(recipe.layer_widths, tuple):
        return recipe.layer_widths
    count = recipe.num_stacks or (3 if recipe.architecture == "nbeats" else 2)
    return (recipe.layer_widths or recipe.hidden_size,) * count


def linear_init(architecture, value):
    """Validates initialization of linear target projections."""
    if value is not None:
        if architecture not in ("dlinear", "nlinear"):
            raise ValueError("const_init requires dlinear or nlinear")
        if not isinstance(value, bool):
            raise ValueError("const_init must be a boolean")
    return value


def tcn_weight_norm(architecture, value):
    """Checks the optional per-filter normalization switch."""
    if value is not None:
        if architecture != "tcn":
            raise ValueError("weight_norm requires tcn")
        if not isinstance(value, bool):
            raise ValueError("weight_norm must be a boolean")
    return value


def temporal(architecture, context, kernel, base, layers):
    """Checks DLinear smoothing or TCN convolution sizes and dilation."""
    if architecture == "dlinear" and base is None:
        if kernel is not None:
            kernel = _validation.positive(kernel, "kernel_size")
            if kernel > max(25, context):
                raise ValueError("kernel_size cannot exceed max(25, context)")
        return kernel, None
    if architecture != "tcn":
        if kernel is not None or base is not None:
            raise ValueError(
                "kernel_size needs dlinear or tcn, dilation_base needs tcn"
            )
        return None, None
    if kernel is not None:
        kernel = _validation.positive(kernel, "kernel_size")
        if not 2 <= kernel <= max(context, 3):
            raise ValueError(
                "kernel_size must be between 2 and max(context, 3)"
            )
    if base is not None:
        base = _validation.positive(base, "dilation_base")
        if base > (kernel or 3):
            raise ValueError("dilation_base cannot exceed kernel_size")
    dilations(int(context), kernel or 3, base or 2, layers)
    return kernel, base


def dilations(context, kernel, base, layers):
    """Returns a bounded schedule with contiguous receptive field."""
    result = []
    field = 1
    dilation = 1
    for _ in range(layers or 64):
        padding = (kernel - 1) * dilation
        if padding > 8 * context:
            raise ValueError("TCN left padding cannot exceed eight contexts")
        result.append(dilation)
        field += padding
        if layers is None and field >= context:
            return result
        dilation *= base
    if layers is None:
        raise ValueError("Covering context needs more than 64 TCN layers")
    return result


def fusion_settings(
    architecture, width, heads, embedding, full, layers
) -> tuple[int | None, int | None, bool | None, int | None]:
    """Checks the head count and any TFT-only settings."""
    if architecture != "tft" and any(
        value is not None for value in (embedding, full, layers)
    ):
        raise ValueError("Temporal fusion settings require architecture='tft'")
    if heads is not None:
        if architecture not in ("tft", "transformer", "patchtst"):
            raise ValueError(
                "num_attention_heads requires tft, transformer or patchtst"
            )
        heads = _validation.positive(heads, "num_attention_heads")
        if max(4, int(width)) % heads:
            raise ValueError(
                "num_attention_heads must divide max(4, hidden_size)"
            )
    if embedding is not None:
        embedding = _validation.positive(embedding, "hidden_continuous_size")
    if full is not None and not isinstance(full, bool):
        raise ValueError("full_attention must be a boolean")
    if layers is not None:
        layers = _validation.positive(layers, "lstm_layers")
        # Constructing a stacked LSTM iterates over every layer on load.
        if layers > 32:
            raise ValueError("lstm_layers cannot exceed 32")
    return heads, embedding, full, layers


def patch_size(context: int, length: int | None) -> int:
    """Defaults to a third of the context, capped at sixteen steps."""
    return length or min(16, max(1, context // 3))


def _depth(value, name):
    if value is None:
        return None
    value = _validation.positive(value, name)
    if value > 32:
        raise ValueError(f"{name} cannot exceed 32")
    return value


def transformer(architecture, context, encoders, decoders, width, length, step):
    """Checks encoder and decoder depths and the support of patch tokens."""
    if architecture not in ("transformer", "patchtst") and width is not None:
        raise ValueError("dim_feedforward requires transformer or patchtst")
    if encoders is not None and architecture not in (
        "transformer",
        "patchtst",
        "tide",
    ):
        raise ValueError(
            "num_encoder_layers requires transformer, patchtst or tide"
        )
    if decoders is not None and architecture not in ("transformer", "tide"):
        raise ValueError("num_decoder_layers requires transformer or tide")
    if architecture != "patchtst" and (length is not None or step is not None):
        raise ValueError("patch_length and patch_stride require patchtst")
    encoders = _depth(encoders, "num_encoder_layers")
    decoders = _depth(decoders, "num_decoder_layers")
    if width is not None:
        width = _validation.positive(width, "dim_feedforward")
    if length is not None:
        length = _validation.positive(length, "patch_length")
        if length > context:
            raise ValueError("patch_length cannot exceed context")
    if step is not None:
        step = _validation.positive(step, "patch_stride")
        if step > patch_size(context, length):
            raise ValueError("patch_stride cannot exceed patch_length")
    return encoders, decoders, width, length, step


def dense(architecture, latent, hidden, features, before):
    """Checks TiDE and TSMixer decoder dimensions and normalization."""
    if architecture != "tide" and (latent is not None or hidden is not None):
        raise ValueError(
            "decoder_output_dim and temporal_decoder_hidden require tide"
        )
    if architecture != "tsmixer" and (
        features is not None or before is not None
    ):
        raise ValueError("ff_size and normalize_before require tsmixer")
    if before is not None and not isinstance(before, bool):
        raise ValueError("normalize_before must be a boolean")
    if latent is not None:
        latent = _validation.positive(latent, "decoder_output_dim")
    if hidden is not None:
        hidden = _validation.positive(hidden, "temporal_decoder_hidden")
    if features is not None:
        features = _validation.positive(features, "ff_size")
    return latent, hidden, features, before


def mask_rate(rate, name: str) -> float:
    """Checks a probability for inverted dropout."""
    if (
        not isinstance(rate, (int, float, np.integer, np.floating))
        or isinstance(rate, (bool, np.timedelta64))
        or not 0 <= rate < 1
    ):
        raise ValueError(f"{name} must be a number in [0, 1)")
    return float(rate)


def dropout(rate, architecture: str, family: str | None) -> float:
    """Validates stochastic regularization for nonlinear point forecasters."""
    rate = mask_rate(rate, "dropout")
    if rate and (family or architecture in ("dlinear", "nlinear")):
        raise ValueError("dropout requires a nonlinear point forecaster")
    return float(rate)


def named(value, name, choices):
    """Normalizes a case-insensitive neural option."""
    if value is None:
        return None
    if not isinstance(value, str) or value.lower() not in choices:
        raise ValueError(f"{name} must be one of {choices}")
    return value.lower()


def recurrent(architecture, layers, rate, widths, activation, mask):
    """Validates interlayer regularization and direct decoder settings."""
    if rate and (architecture not in _RECURRENT or (layers or 1) < 2):
        raise ValueError(
            "recurrent_dropout requires a recurrent model with num_layers >= 2"
        )
    if widths is not None and architecture not in _DIRECT:
        raise ValueError("hidden_fc_sizes requires gru, lstm or rnn")
    if architecture in ("transformer", "patchtst"):
        return rate, widths, named(activation, "activation", FEED)
    if activation is not None and architecture not in _DIRECT:
        raise ValueError(
            "activation requires gru, lstm, rnn, transformer or patchtst"
        )
    if widths is not None:
        if not isinstance(widths, (tuple, list)) or len(widths) > 32:
            raise ValueError("hidden_fc_sizes requires 0 to 32 widths")
        widths = tuple(
            _validation.positive(n, "hidden_fc_sizes") for n in widths
        )
        if not widths and (activation is not None or mask):
            raise ValueError(
                "activation and dropout need a nonempty hidden_fc_sizes"
            )
    choices = ("silu", "relu", "gelu", "tanh", "sigmoid")
    return rate, widths, named(activation, "activation", choices)


def embedding_sizes(architecture, sizes):
    """Validates TFT widths and restores the ordered pairs stored in JSON."""
    if sizes is None:
        return None
    if architecture != "tft":
        raise ValueError("categorical_embedding_sizes requires tft")
    return _embedding_widths(sizes, "categorical_embedding_sizes")


def embedding_options(sizes, old):
    """Validates compact tables independently of the legacy TFT option."""
    if sizes is None:
        return None
    if old is not None:
        raise ValueError(
            "Use only one of static_embeddings and categorical_embedding_sizes"
        )
    if isinstance(sizes, str) and sizes == "auto":
        return sizes
    return _embedding_widths(sizes, "static_embeddings")


def _embedding_widths(sizes, name):
    if isinstance(sizes, abc.Mapping):
        sizes = tuple(sizes.items())
    if not isinstance(sizes, (tuple, list)) or not sizes:
        raise ValueError(f"{name} requires a nonempty field-to-width mapping")
    result = {}
    for pair in sizes:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{name} requires field and width pairs")
        key, width = pair
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError(f"{name} requires unique nonempty field names")
        result[key] = _validation.positive(width, name)
    return tuple(sorted(result.items()))


def switch(architecture, kind, name, value):
    """Checks an opt-in flag specific to one network."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    if value and architecture != kind:
        raise ValueError(f"{name} requires {kind}")
