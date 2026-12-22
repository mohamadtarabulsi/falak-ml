# SPDX-License-Identifier: SUL-1.0
"""Forecasts and predictions from tables, with checks of what they are worth."""

from importlib import metadata

try:
    __version__ = metadata.version("falak-ml")
except metadata.PackageNotFoundError:
    __version__ = "without an installed package"
