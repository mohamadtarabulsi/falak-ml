# SPDX-License-Identifier: SUL-1.0
"""Turns inputs into numbers for models that add up effects."""

from sklearn import compose
from sklearn import impute
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.tables import _scaling


def dense() -> compose.ColumnTransformer:
    """Fills gaps, limits extremes and gives every category a column."""
    numbers = pipeline.make_pipeline(
        impute.SimpleImputer(
            strategy="median", add_indicator=True, keep_empty_features=True
        ),
        _scaling.distances(),
    )
    categories = preprocessing.OneHotEncoder(
        handle_unknown="ignore", min_frequency=5, sparse_output=False
    )
    chosen = compose.make_column_selector
    return compose.make_column_transformer(
        (numbers, chosen(dtype_include="number")),
        (categories, chosen(dtype_include="category")),
        verbose_feature_names_out=False,
    )
