# SPDX-License-Identifier: SUL-1.0
"""Validates Transformer factories and keeps Python code out of archives."""

from __future__ import annotations

import copy
import dataclasses
import inspect

from falak_ml.forecast import _neural_architecture as settings


def _identifier(factory, name):
    if factory is None:
        return None
    if (
        not (inspect.isfunction(factory) or inspect.isclass(factory))
        or factory.__name__ == "<lambda>"
        or not factory.__module__
    ):
        raise ValueError(f"{name} must be a named function or class")
    return f"{factory.__module__}.{factory.__qualname__}"


def factories(architecture, encoder, decoder, encoders, decoders, heads, norm):
    """Rejects architecture controls that replacements would silently ignore."""
    if encoder is not None or decoder is not None:
        if architecture != "transformer":
            raise ValueError("Custom blocks require transformer")
        if (encoder is not None and encoders is not None) or (
            decoder is not None and decoders is not None
        ):
            raise ValueError("Configure layer counts inside the custom block")
        if (
            encoder is not None
            and decoder is not None
            and (heads is not None or norm is not None)
        ):
            raise ValueError("Configure heads and normalization in the blocks")
        _identifier(encoder, "custom_encoder")
        _identifier(decoder, "custom_decoder")
    return encoder, decoder


def metadata(recipe):
    """Writes names for comparison, without serializing callable objects."""
    clean = dataclasses.replace(
        recipe, custom_encoder=None, custom_decoder=None
    )
    fields = dataclasses.asdict(clean)
    for name in ("conditional", "mixed_precision", "linear_skip"):
        if not getattr(recipe, name):
            del fields[name]
    if recipe.devices == 1:
        del fields["devices"]
    if recipe.tide is None:
        del fields["tide"]
    else:
        fields["tide"] = dict(recipe.tide)
    for name in ("custom_encoder", "custom_decoder"):
        factory = getattr(recipe, name)
        if factory is None:
            # Preserve the fingerprint of legacy training checkpoints.
            del fields[name]
        else:
            fields[name] = _identifier(factory, name)
    return fields


def saved(fields):
    """Turns off options that are newer than the file they are read from."""
    return {"linear_skip": False, **fields}


def loader(neural, encoder, decoder):
    """Checks supplied code without importing anything named in a file."""

    def rebuild(**fields):
        for name, factory in (
            ("custom_encoder", encoder),
            ("custom_decoder", decoder),
        ):
            if fields.get(name) != _identifier(factory, name):
                raise LookupError(f"Supply the original {name} to load_neural")
            fields[name] = factory
        return neural(**saved(fields))

    return rebuild


def build(factory, width, name):
    """Creates an isolated module with state compatible with numeric NPZ."""
    import torch  # pylint: disable=import-outside-toplevel

    module = factory(width)
    if not isinstance(module, torch.nn.Module):
        raise TypeError(f"{name} must return a torch.nn.Module")
    state = module.state_dict()
    if any(
        not isinstance(item, torch.Tensor) or item.dtype != torch.float32
        for item in state.values()
    ) or any(key not in state for key, _ in module.named_buffers()):
        raise ValueError(f"{name} requires persistent float32 state")
    # Protect earlier fits even if a caller accidentally reuses a module.
    return copy.deepcopy(module)


def validate(result, reference, name):
    """Requires one output token with the original width at every position."""
    import torch  # pylint: disable=import-outside-toplevel

    if (
        not isinstance(result, torch.Tensor)
        or result.shape != reference.shape
        or result.device != reference.device
        or result.dtype != reference.dtype
    ):
        raise ValueError(f"{name} must preserve shape, device and dtype")


def switches(architecture, conditional, linear_skip):
    """Checks two options that only some networks have."""
    settings.switch(architecture, "tsmixer", "conditional", conditional)
    recurrent = architecture in ("gru", "lstm", "rnn")
    if linear_skip is None:
        return conditional, recurrent
    kind = architecture if recurrent else "gru, lstm or rnn"
    return conditional, settings.switch(
        architecture, kind, "linear_skip", linear_skip
    )


def attention_options(architecture, norm_type, feed_forward):
    """Rejects options that would otherwise be silently ignored."""
    if norm_type is not None and architecture not in (
        "transformer",
        "patchtst",
        "tft",
    ):
        raise ValueError("norm_type requires transformer, patchtst or tft")
    if feed_forward is not None and architecture != "tft":
        raise ValueError("feed_forward requires tft")
    return (
        settings.named(
            norm_type, "norm_type", ("layernorm", "layernormnobias", "rmsnorm")
        ),
        settings.named(
            feed_forward,
            "feed_forward",
            (*settings.FEED, "gatedresidualnetwork"),
        ),
    )
