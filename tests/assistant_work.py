# SPDX-License-Identifier: SUL-1.0
"""A small shop, and a quick forecast of it for several test files."""

import numpy as np
import pandas as pd

from falak_ml.assistant import _forecasts

QUICK = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}


def silent(*_, **__):
    """Takes the stages of a run."""


def sales(days=120, ahead=0, stores=("north", "south")):
    """Weekly pattern around 100 and 200 with a little noise."""
    rng = np.random.default_rng(5)
    parts = []
    for size, store in enumerate(stores, 1):
        week = 1 + 0.3 * np.sin(np.arange(days + ahead) * 2 * np.pi / 7)
        sold = 100 * size * week + rng.normal(size=len(week))
        parts.append(
            pd.DataFrame(
                {
                    "Date": pd.date_range("2026-01-01", periods=days + ahead),
                    "Store": store,
                    "Sales": sold.round(2),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def forecast(folder, frame, **options):
    """Forecasts a table for a week with two quick models."""
    path = folder / "sales.csv"
    frame.to_csv(path, index=False)
    given = {
        "target": None,
        "date": None,
        "series": None,
        "quality": "fast",
        "changes": QUICK,
        "sheet": None,
        "folder": str(folder / "run"),
        "web": False,
        "said": silent,
    }
    return _forecasts.forecast(str(path), "1 week", **{**given, **options})
