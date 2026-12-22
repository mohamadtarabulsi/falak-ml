# SPDX-License-Identifier: SUL-1.0
"""Predict a column of an ordinary table, with or without dates."""

from falak_ml import _installed
from falak_ml.tables.media_settings import media_models
from falak_ml.tables.media_settings import MediaSettings
from falak_ml.tables.table_models import KumoTabular
from falak_ml.tables.table_models import TabICL
from falak_ml.tables.table_models import TabSil
from falak_ml.tables.table_predictor import TablePredictor

__all__ = [
    "KumoTabular",
    "MediaSettings",
    "TabICL",
    "TabSil",
    "TablePredictor",
    "media_models",
]
