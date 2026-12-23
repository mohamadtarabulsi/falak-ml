# SPDX-License-Identifier: SUL-1.0
"""Predict a column of an ordinary table, with or without dates."""

from falak_ml import _installed
from falak_ml.tables.chances import ChanceCheck
from falak_ml.tables.chances import check_chances
from falak_ml.tables.every_column import try_columns
from falak_ml.tables.media_settings import media_models
from falak_ml.tables.media_settings import MediaSettings
from falak_ml.tables.table_models import KumoTabular
from falak_ml.tables.table_models import TabICL
from falak_ml.tables.table_models import TabSil
from falak_ml.tables.table_predictor import TablePredictor
from falak_ml.tables.unusual_rows import unusual_rows
from falak_ml.tables.unusual_rows import UnusualRows

__all__ = [
    "ChanceCheck",
    "KumoTabular",
    "MediaSettings",
    "TabICL",
    "TabSil",
    "TablePredictor",
    "UnusualRows",
    "check_chances",
    "media_models",
    "try_columns",
    "unusual_rows",
]
