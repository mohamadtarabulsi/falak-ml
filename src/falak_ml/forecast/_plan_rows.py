# SPDX-License-Identifier: SUL-1.0
"""Cuts a plan that is longer than the forecast."""

import pandas as pd

from falak_ml.forecast import _row_errors
from falak_ml.forecast.panel import _normalize


def needed(source: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """Leaves out rows after the last forecast date of their series.

    Their inputs may be blank or published late, because no forecast reads
    them. Unknown series stay, so that a comparison with the forecast dates
    can name them. So do all rows of a plan that isn't longer than the
    forecast, because it lacks a date or starts too late.

    Args:
        source: Planned rows with ds and any inputs, without y.
        expected: One row per series and forecast date.
    """
    if len(source) <= len(expected):
        return source
    keys = _normalize(source.assign(y=0.0), ())
    later = _row_errors.later(keys, expected)
    return source[~later] if later.any() else source
