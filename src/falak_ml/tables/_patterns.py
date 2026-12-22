# SPDX-License-Identifier: SUL-1.0
"""Compares names by their spelling, so that similar ones look alike."""

import numpy as np
import pandas as pd
from sklearn import decomposition
from sklearn import pipeline
from sklearn.feature_extraction import text

# Patterns to keep of each column. The first ones explain the most.
MOST = 20


def learn(names: pd.Series) -> pipeline.Pipeline | None:
    """Finds parts of names, so that Officer II resembles Officer III.

    Returns:
        The strongest patterns, or none if names share no part or all of
        them share the same ones.
    """
    parts = text.TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        min_df=2,
        max_features=5000,
        sublinear_tf=True,
    )
    different = names.drop_duplicates()
    try:
        found = parts.fit_transform(different)
    except ValueError:
        return None
    if (found.max(axis=0) - found.min(axis=0)).max() == 0:
        return None
    width = min(MOST, found.shape[1])
    topics = decomposition.TruncatedSVD(width, random_state=0)
    return pipeline.make_pipeline(parts, topics).fit(different)


def place(patterns: pipeline.Pipeline, names: pd.Series) -> np.ndarray:
    """Measures each pattern in each name, once per different name."""
    codes, different = pd.factorize(names)
    return patterns.transform(different)[codes]
