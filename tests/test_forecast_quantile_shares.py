# SPDX-License-Identifier: SUL-1.0
"""Presets draw fewer rows per tree for large stacked quantile models."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _quantile_candidates as candidates

_LEVELS = (0.1, 0.5, 0.9)


def _panel(ids, size, *, seed=0):
    """Draws hourly series with a daily cycle and uneven noise."""
    rng = np.random.default_rng(seed)
    hour = np.arange(size)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": f"s{i}",
                    "ds": pd.date_range("2025-01-01", periods=size, freq="h"),
                    "y": 50
                    + 10 * np.sin(2 * np.pi * hour / 24 + i)
                    + rng.normal(0, 2 + (hour % 24 > 12), size),
                }
            )
            for i in range(ids)
        ],
        ignore_index=True,
    )


def _shares(models):
    """Reads the share of rows per tree of every candidate and level."""
    return {
        name: {model.estimator.subsample for model in recipe.models}
        for name, recipe in models.items()
        if hasattr(recipe, "models")
    }


@pytest.mark.parametrize(
    ("rows", "leads", "share"),
    [(500, 8, 1.0), (1000, 8, 0.5), (1000, 48, 0.1), (90, 1, 1.0)],
)
def test_share_follows_the_rows_of_the_stacked_model(rows, leads, share):
    options = dict(freq="h", known=(), horizon=range(1, leads + 1))
    data = _panel(1, rows)
    for preset in ("boosted", "all"):
        shares = _shares(
            candidates.lineup(None, _LEVELS, preset, options=options, data=data)
        )
        # A separate model per lead has too few rows to thin out.
        assert shares["direct"] == {1.0}
        assert shares["stacked"] == {share}


def test_small_panels_keep_the_model_with_all_rows():
    data = _panel(1, 60)
    options = dict(horizon=2, freq="h", windows=2, ensemble=False)
    preset = forecast.auto_quantiles(data, **options)
    usual = {"stacked": forecast.quantile_regression(strategy="stacked")}
    manual = forecast.auto_quantiles(data, usual, **options)
    rows = preset.future[preset.future["model"] == "stacked"]
    pd.testing.assert_frame_equal(rows.reset_index(drop=True), manual.future)


def test_fewer_rows_per_tree_keep_the_accuracy():
    data = _panel(4, 220)
    horizon = 24
    options = dict(freq="h", known=(), horizon=range(1, horizon + 1))
    fast = candidates.lineup(None, _LEVELS, options=options, data=data)
    models = {
        "fast": fast["stacked"],
        "full": forecast.quantile_regression(_LEVELS, strategy="stacked"),
    }
    assert _shares(models)["fast"] == {4000 / (880 * 24)}
    rows = forecast.probabilistic(
        data, models, horizon=horizon, windows=1, freq="h"
    )
    error = rows["actual"] - rows["prediction"]
    loss = np.maximum(rows["quantile"] * error, (rows["quantile"] - 1) * error)
    losses = loss.groupby(rows["model"]).mean()
    assert losses["fast"] < 1.03 * losses["full"]


def test_weights_and_saved_files_use_the_same_share(tmp_path):
    data = _panel(2, 420)
    options = dict(quantiles=(0.2, 0.8), windows=1, ensemble=False)
    plain = forecast.Predictor(6, freq="h").fit_quantiles(data, **options)
    result = forecast.Predictor(
        6, freq="h", sample_weight="weight"
    ).fit_quantiles(data.assign(weight=1.0), **options)
    path = tmp_path / "ranges"
    result.save(path, data_only=True)
    loaded = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(loaded.future, result.future)
    # pylint: disable-next=protected-access
    recipes = [item._models["stacked"] for item in (result, loaded)]
    share = 4000 / (840 * 6)
    models = {"weighted": recipes[0].recipe, "loaded": recipes[1].recipe}
    # pylint: disable-next=protected-access
    models["plain"] = plain._models["stacked"]
    assert _shares(models) == dict.fromkeys(models, {share})
