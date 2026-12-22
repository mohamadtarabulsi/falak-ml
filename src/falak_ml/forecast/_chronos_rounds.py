# SPDX-License-Identifier: SUL-1.0
"""Reports forecasts longer than a Chronos checkpoint predicts at once."""

from collections import abc
import contextlib
import importlib
import warnings

_ADVICE = "We recommend keeping"


def warn(steps: int, limit: int) -> None:
    """Tells that a long forecast continues from its own predictions."""
    if steps <= limit:
        return
    warnings.warn(
        f"This checkpoint predicts {limit} steps at a time and the forecast "
        f"needs {steps}, including any reporting delay. Steps after the "
        f"first {limit} continue from predicted values, so expect larger "
        "errors there. Shorten the horizon, use a coarser freq or pick a "
        "checkpoint that predicts more steps at a time.",
        stacklevel=4,
    )


@contextlib.contextmanager
def quiet(family: str) -> abc.Iterator[None]:
    """Hides the provider's own advice, which it repeats for every batch."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", _ADVICE)
        if family != "ChronosPipeline":
            yield
            return
        # Chronos-T5 writes to a log instead of warning.
        logger = importlib.import_module("chronos.chronos").logger

        def other(record) -> bool:
            return _ADVICE not in record.getMessage()

        logger.addFilter(other)
        try:
            yield
        finally:
            logger.removeFilter(other)
