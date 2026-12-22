# SPDX-License-Identifier: SUL-1.0
"""Schedules weight updates separately from released feature updates."""

from falak_ml.forecast import _validation


def interval(refit, name="refit"):
    """Returns the origin spacing or None for a single initial fit."""
    if isinstance(refit, bool):
        return 1 if refit else None
    return _validation.positive(refit, name)


def blocks(origins: list, refit: bool | int) -> list[list]:
    """Splits ordered origins so that no block needs fits of another one."""
    size = interval(refit) or len(origins)
    return [origins[i : i + size] for i in range(0, len(origins), size)]


class Schedule:
    """Keeps only estimators from the last scheduled issue date."""

    def __init__(self, refit):
        self._interval = interval(refit)
        self._index = 0
        self._fitting = False
        self._fits = {}

    def start(self):
        """Starts one distinct origin, possibly with several release delays."""
        self._fitting = self._index == 0 or (
            self._interval is not None and self._index % self._interval == 0
        )
        if self._fitting:
            self._fits.clear()
        self._index += 1

    def get(self, key, vocabulary, factory, *args):
        """Prevents silently changing encodings or using an untrained lead."""
        if self._fitting:
            self._fits[key] = vocabulary, factory(*args)
        if key not in self._fits or self._fits[key][0] != vocabulary:
            raise ValueError(
                "Release delays, forecast leads or categories changed between "
                "fits. Refit at each origin with refit=True or "
                "validation_refit=True."
            )
        return self._fits[key][1]
