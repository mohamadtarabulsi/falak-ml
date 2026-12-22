# SPDX-License-Identifier: SUL-1.0
"""Decide how many processors a fit may use."""

import contextlib

import joblib


def every():
    """Trains estimators that leave n_jobs open on every processor.

    A joblib.parallel_config set by the caller takes priority.
    """
    _, jobs = joblib.parallel.get_active_backend()
    if jobs not in (None, 1):
        return contextlib.nullcontext()
    return joblib.parallel_config(
        backend="threading", n_jobs=joblib.cpu_count()
    )


def one():
    """Adds up a forest in a fixed order, so repeated forecasts are equal."""
    return joblib.parallel_config(backend="threading", n_jobs=1)
