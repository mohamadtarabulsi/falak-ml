# SPDX-License-Identifier: SUL-1.0
"""Predict a column of an ordinary table, with or without dates."""

from falak_ml.tables.table_models import KumoTabular
from falak_ml.tables.table_models import TabSil
from falak_ml.tables.table_predictor import TablePredictor

__all__ = ["KumoTabular", "TabSil", "TablePredictor"]
