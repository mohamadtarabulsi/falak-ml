# SPDX-License-Identifier: SUL-1.0
"""Runs a local model on each series and names the one that fails."""

from collections import abc
import contextlib
from typing import Any

import numpy as np

from falak_ml.forecast import _regression_features as features


class NoFitError(ValueError):
    """A local model found no usable fit for one series."""


# Failures that local_fallback replaces by repeating recent values.
RECOVERABLE = (
    NoFitError,
    np.linalg.LinAlgError,
    FloatingPointError,
    OverflowError,
)


@contextlib.contextmanager
def numerical(message: str) -> abc.Iterator[None]:
    """Raises NoFitError(message) on overflow or for a singular matrix."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            yield
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise NoFitError(message) from error


def each(
    panel: features.Panel, fit: abc.Callable, *columns: abc.Iterable
) -> list[Any]:
    """Calls fit once per series, in the order of the panel's rows.

    Args:
        panel: Aligned panel that the series come from.
        fit: Function of one item from each column.
        *columns: Inputs with one item per series, such as panel.targets.

    Returns:
        One result per series.

    Raises:
        Exception: The error of the first series that fails, with its name
            in the message.
    """
    ids = panel.keys["unique_id"].unique()
    results = []
    for uid, *inputs in zip(ids, *columns, strict=True):
        try:
            results.append(fit(*inputs))
        except ImportError:
            raise
        except Exception as error:
            message = f"Series {str(uid)!r}: {error}"
            if isinstance(error, RECOVERABLE):
                message = message.rstrip(".") + (
                    ". For point forecasts, forecast.local_fallback(model) "
                    "repeats recent values for such a series."
                )
            error.args = (message,)
            raise
    return results
