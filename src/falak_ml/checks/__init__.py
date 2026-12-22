# SPDX-License-Identifier: SUL-1.0
"""Check a finished model without training or changing it."""

from falak_ml import _installed
from falak_ml.checks import _catalog
from falak_ml.checks._case import Case
from falak_ml.checks._registry import checks
from falak_ml.checks._registry import failed
from falak_ml.checks._registry import Finding
from falak_ml.checks._registry import passed
from falak_ml.checks._registry import register
from falak_ml.checks._registry import unknown
from falak_ml.checks.model_check import check_model
from falak_ml.checks.model_check import ModelCheck

__all__ = [
    "Case",
    "Finding",
    "ModelCheck",
    "check_model",
    "checks",
    "failed",
    "passed",
    "register",
    "unknown",
]

_catalog.fill()
