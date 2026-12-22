# SPDX-License-Identifier: SUL-1.0
"""Choose the inputs without future values that a local recipe receives."""

from falak_ml.forecast import checkpoints
from falak_ml.forecast import hub


def select(recipe, config) -> dict[str, tuple[str, ...]] | None:
    """Names the inputs without future values that a recipe may read.

    Only published networks get them. A user's own function may call a model
    that refuses inputs which it does not read.

    Args:
        recipe: A local recipe or function.
        config: Predictor settings with the names in each role.

    Returns:
        The names by role, or None if there is nothing to pass on.
    """
    names = ("static", "categorical", "past")
    roles = {name: getattr(config, name) for name in names}
    if not any(roles.values()):
        return None
    reads = isinstance(recipe, (checkpoints.Checkpoint, hub.HubModel))
    if reads or getattr(recipe, "reads_inputs", False):
        return roles
    return None
