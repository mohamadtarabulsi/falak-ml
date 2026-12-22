# SPDX-License-Identifier: SUL-1.0
"""Validates schedules and pairs N-HiTS block widths with resolutions."""

from falak_ml.forecast import _validation

_DEFAULT_POOLS = (4, 2, 1)


def _schedule(raw, name):
    """Normalizes flat or grouped settings into one factor per block."""

    def sequence(value):
        return isinstance(value, (tuple, list))

    if raw is None:
        return None
    if not sequence(raw) or not 1 <= len(raw) <= 64:
        raise ValueError(f"{name} requires a list or tuple of 1 to 64 blocks")
    groups = raw if sequence(raw[0]) else [raw]
    values = []
    for group in groups:
        if not sequence(group) or not 1 <= len(group) <= 64 - len(values):
            raise ValueError(
                f"{name} requires nonempty groups, up to 64 blocks"
            )
        values.extend(_validation.positive(item, name) for item in group)
    return tuple(values)


def schedules(architecture, context, pools, factors, maximum):
    """Validates independent pooling and interpolation schedules for N-HiTS."""
    if architecture != "nhits" and any(
        value is not None for value in (pools, factors, maximum)
    ):
        raise ValueError("Multirate settings require architecture='nhits'")
    if maximum is not None and not isinstance(maximum, bool):
        raise ValueError("max_pool must be a boolean")
    pools = _schedule(pools, "pooling_kernel_sizes")
    factors = _schedule(factors, "n_freq_downsample")
    if pools and max(pools) > context:
        raise ValueError("pooling_kernel_sizes cannot exceed context")
    if factors and factors[-1] != 1:
        raise ValueError("n_freq_downsample must end in 1")
    if pools and factors and len(pools) != len(factors):
        raise ValueError("Pooling and interpolation need equal block counts")
    return pools, factors, maximum


def count_blocks(pools, factors):
    """Counts residual blocks after flattening the supplied schedules."""
    return len(pools or factors or _DEFAULT_POOLS)


def resolutions(recipe):
    """Pairs each block's pooling and sampling factors with its hidden width."""
    pools = recipe.pooling_kernel_sizes
    factors = recipe.n_freq_downsample
    count = count_blocks(pools, factors)
    if pools or factors:
        pools = pools or (1,) * count
        back = future = factors or (1,) * count
    else:
        # Earlier checkpoints used dense backcasts at all resolutions.
        pools = tuple(min(width, recipe.context) for width in _DEFAULT_POOLS)
        back = (1,) * count
        future = pools
    widths = recipe.layer_widths or recipe.hidden_size
    if not isinstance(widths, tuple):
        widths = (widths,) * count
    yield from zip(pools, back, future, widths, strict=True)
