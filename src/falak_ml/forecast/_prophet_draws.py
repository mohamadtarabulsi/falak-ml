# SPDX-License-Identifier: SUL-1.0
"""Draw Prophet trajectories without reseeding the caller's NumPy stream."""

import numpy as np

from falak_ml.forecast.chronos import _RNG_LOCK


def draw(fits: list, seed: int) -> np.ndarray:
    """Simulate each fitted Prophet model in order from one seeded stream."""
    # Prophet reads NumPy's global stream. The lock also covers the other
    # models that seed it, so parallel threads cannot mix their draws.
    with _RNG_LOCK:
        state = np.random.get_state()
        np.random.seed(seed)
        try:
            return np.stack(
                [
                    model.predictive_samples(frame)["yhat"]
                    for model, frame in fits
                ]
            )
        finally:
            np.random.set_state(state)
