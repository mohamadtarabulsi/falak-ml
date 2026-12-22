# SPDX-License-Identifier: SUL-1.0
"""Checks requests that a fine-tuning function cannot carry out."""

import pathlib

import pandas as pd
import pytest

from falak_ml.forecast import refine


def _data() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=20)
    return pd.DataFrame({"unique_id": "a", "ds": dates, "y": range(20)})


@pytest.mark.parametrize(
    "model, trainer",
    [
        ("amazon/chronos-2", "finetune_chronos"),
        ("Datadog/Toto-2.0-4m", "finetune_toto"),
    ],
)
def test_other_family(tmp_path: pathlib.Path, model: str, trainer: str) -> None:
    """Names the function that trains a published model of another family."""
    with pytest.raises(ValueError, match=f"{model} with {trainer}[.]"):
        refine.finetune_t0(
            _data(), tmp_path / "fit", horizon=1, checkpoint=model
        )
