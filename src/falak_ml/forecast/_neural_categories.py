# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0 AND MIT
"""Compact static categorical fields for pooled neural forecasts."""

from falak_ml.forecast import _ragged


# Adapted from get_embedding_size in Darts 0.48.1,
# darts/models/components/tft_submodels.py, originally PyTorch Forecasting.
# Copyright 2019 Unit8 SA. Copyright 2020 Jan Beitner.
# License notices in THIRD_PARTY_NOTICES.md. Changes: the width cap is fixed.
def width(count):
    """Chooses a small embedding width from the training vocabulary size."""
    if count <= 2:
        return 1
    return min(round(1.6 * count**0.56), 100)


def dimensions(recipe, categories):
    """Pairs cardinalities with configured widths in fitted field order."""
    sizes = recipe.static_embeddings
    if not sizes:
        return ()
    configured = {} if sizes == "auto" else dict(sizes)
    if not categories or (
        configured and configured.keys() != {k for k, _ in categories}
    ):
        raise ValueError("static_embeddings must match the categorical fields")
    return tuple(
        (size, configured[key] if configured else width(size))
        for key, size in categories
    )


class Indexed(_ragged.Schema):
    """Keeps one integer index per categorical field in both input grids."""

    def fixed(self, frame):
        """Collects continuous fields followed by training vocabulary codes."""
        keys = self.static + tuple(key for key, _ in self.vocabulary)
        return frame[list(keys)].to_numpy(dtype=float, copy=True)


def encoding(schema, enabled):
    """Selects storage for the fitted vocabulary without changing its order."""
    if not enabled:
        return schema
    if not schema.vocabulary:
        raise ValueError("static_embeddings requires categorical fields")
    if any(len(levels) > 2**24 for _, levels in schema.vocabulary):
        raise ValueError("static_embeddings exceeds exact float32 index range")
    return Indexed(
        schema.freq,
        schema.known,
        schema.static,
        schema.past,
        schema.vocabulary,
        schema.known_by_horizon,
    )


def widths(schema):
    """Returns the input channel count per field before any neural layers."""
    return tuple(
        (key, 1 if isinstance(schema, Indexed) else len(levels))
        for key, levels in schema.vocabulary
    )
