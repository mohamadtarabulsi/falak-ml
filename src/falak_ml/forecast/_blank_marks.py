# SPDX-License-Identifier: SUL-1.0
"""Tell a blank that says no from one where a value is not known."""

import pandas as pd

from falak_ml.forecast import _messy_text as text

MOST_WORDS = 8
MOST_BLANK = 0.5
# Share of blanks from which they say something beside a single word.
_SOME_BLANK = 0.05
NO = {"no", "n", "false", "0", "none"}


def means_no(values: pd.Series) -> bool:
    """Tells whether a blank says no, as beside yes or names of promotions.

    Beside several numbers, such as prices, it only means that one is unknown,
    and so it does if the column also holds the word no.
    """
    number = pd.api.types.is_numeric_dtype(values)
    blank, entries = values.isna().mean(), values.dropna().drop_duplicates()
    if blank < _SOME_BLANK or len(entries) > (1 if number else MOST_WORDS):
        return False
    said = text.whole(entries).astype(str).str.strip().str.lower()
    if said.isin(NO).any():
        return False
    yes = ["1", "true"] if number else said.iloc[:1]
    return bool(blank > MOST_BLANK or said.isin(yes).all())
