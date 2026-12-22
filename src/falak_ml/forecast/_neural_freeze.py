# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0 AND MIT
"""Selects named neural parameters for a single fine-tuning run."""

# Adapted from Darts 0.48.1 _verify_enable_finetuning and _setup_finetuning
# in darts/models/forecasting/torch_forecasting_model.py.
# Copyright 2019 Unit8 SA. License notice in THIRD_PARTY_NOTICES.md.
# Validate each pattern, match case-sensitively across platforms and bind
# the resolved parameter names to the checkpoint before training a new copy.

import difflib
import fnmatch

Selection = dict[str, list[str] | tuple[str, ...]]


def resolve(
    names: tuple[str, ...], selection: Selection | None
) -> tuple[str, ...] | None:
    """Returns trainable names in network order, or None for default updates."""
    if selection is None:
        return None
    if not isinstance(selection, dict) or len(selection) != 1:
        raise ValueError("parameters must specify exactly freeze or unfreeze")
    mode, patterns = next(iter(selection.items()))
    if mode not in ("freeze", "unfreeze"):
        raise ValueError("parameters must specify exactly freeze or unfreeze")
    if (
        not isinstance(patterns, (list, tuple))
        or not patterns
        or not all(isinstance(p, str) and p for p in patterns)
    ):
        raise ValueError("Provide a nonempty list or tuple of string patterns")
    matches = set()
    for pattern in patterns:
        selected = {n for n in names if fnmatch.fnmatchcase(n, pattern)}
        if not selected:
            close = difflib.get_close_matches(pattern, names, cutoff=0)
            raise ValueError(
                f"No parameter matched {pattern!r}. The closest names are "
                + ", ".join(close)
            )
        matches.update(selected)
    make_trainable = mode == "unfreeze"
    trainable = tuple(n for n in names if (n in matches) == make_trainable)
    if not trainable:
        raise ValueError("At least one parameter must remain trainable")
    return trainable
