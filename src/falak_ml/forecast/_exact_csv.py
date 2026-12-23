# SPDX-License-Identifier: SUL-1.0
"""Reads CSV files with every digit, in old and new versions of pandas."""

from typing import Any
import warnings

import pandas as pd


def read(source: Any, **options: Any) -> pd.DataFrame:
    """Reads every decimal exactly, as pandas 3 does without being asked.

    The faster parser of pandas 2 also crashes on codes with a huge exponent,
    such as 02e7987739980d2.

    Args:
        source: File, path or address.
        **options: Other arguments of pandas.read_csv.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ".*float_precision")
        return pd.read_csv(source, float_precision="round_trip", **options)
