# SPDX-License-Identifier: SUL-1.0
"""Validates the optional per-role feature projections for TiDE."""

from collections import abc
import numbers

from falak_ml.forecast import _validation


def check(architecture: str, options: abc.Mapping | None):
    """Freezes a copy of the supplied controls for training and persistence."""
    if options is None:
        return None
    if architecture != "tide" or not isinstance(options, abc.Mapping):
        raise ValueError("tide requires a mapping and architecture='tide'")
    result = {}
    for name, value in options.items():
        if name == "use_layer_norm":
            if not isinstance(value, bool):
                raise ValueError("use_layer_norm must be a bool")
            result[name] = value
        elif name in ("temporal_width_past", "temporal_width_future"):
            if (
                isinstance(value, numbers.Integral)
                and not isinstance(value, bool)
                and value == 0
            ):
                result[name] = 0
            else:
                result[name] = _validation.positive(value, name)
        elif name in (
            "temporal_hidden_size_past",
            "temporal_hidden_size_future",
        ):
            result[name] = _validation.positive(value, name)
        else:
            raise ValueError(f"Unknown tide field {name!r}")
    for role in ("past", "future"):
        width = f"temporal_width_{role}"
        hidden = f"temporal_hidden_size_{role}"
        if result.get(width) == 0 and hidden in result:
            raise ValueError(f"{hidden} requires a nonzero {width}")
    return tuple(sorted(result.items()))
