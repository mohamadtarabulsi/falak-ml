# SPDX-License-Identifier: SUL-1.0
"""Convert tables for a predictor whose dates are whole numbers."""

import pandas as pd

from falak_ml.forecast import _integer_steps

# Both functions read the clock that a predictor keeps in its settings.
# pylint: disable=protected-access


def encoded(config, frame: pd.DataFrame) -> pd.DataFrame:
    """Replaces whole numbers by the timestamps that a fitted state uses."""
    if config.start is None:
        return frame
    return _integer_steps._clock(config).encode(frame)


def decoded(config, frame: pd.DataFrame) -> pd.DataFrame:
    """Restores the labels that the user knows."""
    if config.start is None:
        return frame
    return _integer_steps._decoded(_integer_steps._clock(config), frame)
