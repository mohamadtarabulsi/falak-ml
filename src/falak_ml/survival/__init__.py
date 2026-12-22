# SPDX-License-Identifier: SUL-1.0
"""Predict when something happens, such as a failure or a cancellation."""

from falak_ml import _installed
from falak_ml.survival import _model_checks
from falak_ml.survival.catalog import models
from falak_ml.survival.cause_predictor import CausePredictor
from falak_ml.survival.survival_predictor import SurvivalPredictor

__all__ = ["CausePredictor", "SurvivalPredictor", "models"]

_model_checks.fill()
