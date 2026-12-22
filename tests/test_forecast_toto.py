# SPDX-License-Identifier: SUL-1.0
"""Exercises the Toto interface before any optional packages are needed."""

import importlib
import pathlib
from unittest import mock

import pandas as pd
import pytest

from falak_ml.forecast import toto


@pytest.mark.parametrize(
    "options, message",
    [
        ({"checkpoint": "Datadog/Toto-1.0"}, "Toto 2.0"),
        ({"checkpoint": pathlib.Path("."), "revision": "v1"}, "local"),
        ({"revision": "latest"}, "commit"),
        ({"device": "gpu"}, "device"),
        ({"batch_size": False}, "batch_size"),
        ({"joint": 1}, "booleans"),
        ({"covariates": None}, "booleans"),
        ({"quantiles": [0.05]}, "deciles"),
        ({"quantiles": None}, "deciles"),
        ({"quantiles": [0.1, 0.1]}, "distinct"),
    ],
)
def test_invalid_options(options: dict, message: str) -> None:
    """Rejects unsupported requests before loading any weights."""
    with pytest.raises(ValueError, match=message):
        toto.toto_quantiles(**options)


def test_missing_inputs_and_dependency() -> None:
    """Rejects target leakage and reports the optional installation command."""
    history = pd.DataFrame(
        {"unique_id": "a", "ds": pd.date_range("2025", periods=3), "y": 1}
    )
    future = pd.DataFrame(
        {"unique_id": "a", "ds": [pd.Timestamp("2025-01-04")]}
    )
    with pytest.raises(ValueError, match="history"):
        toto.toto_model()(history, future.assign(y=1), freq="D")
    with pytest.raises(ValueError, match="known"):
        toto.toto_model(covariates=True)(history, future, freq="D")
    with mock.patch.object(importlib, "import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match=r"falak-ml\[toto\]"):
            toto.toto_model()(history, future, freq="D")
