# SPDX-License-Identifier: SUL-1.0
"""Recommends to each customer what to see next."""

from falak_ml import _installed
from falak_ml.recommend import _model_checks
from falak_ml.recommend._catalog import models
from falak_ml.recommend._filters import Bought
from falak_ml.recommend._filters import Disliked
from falak_ml.recommend._filters import Fresh
from falak_ml.recommend._filters import InStock
from falak_ml.recommend._filters import Seen
from falak_ml.recommend._rules import Limit
from falak_ml.recommend._rules import Pin
from falak_ml.recommend._rules import Variety
from falak_ml.recommend._simple import Favorites
from falak_ml.recommend._simple import Newest
from falak_ml.recommend.pipeline import compare
from falak_ml.recommend.pipeline import Pipeline
from falak_ml.recommend.recommender import Recommender

__all__ = [
    "Bought",
    "compare",
    "Disliked",
    "Favorites",
    "Fresh",
    "InStock",
    "Limit",
    "models",
    "Newest",
    "Pin",
    "Pipeline",
    "Recommender",
    "Seen",
    "Variety",
]

_model_checks.fill()
