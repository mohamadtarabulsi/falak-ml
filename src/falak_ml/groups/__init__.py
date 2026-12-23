# SPDX-License-Identifier: SUL-1.0
"""Find customers, products or series that behave alike."""

from falak_ml import _installed
from falak_ml.groups import _model_checks
from falak_ml.groups._lineup import models
from falak_ml.groups.group_finder import GroupFinder

__all__ = ["GroupFinder", "models"]

_model_checks.fill()
