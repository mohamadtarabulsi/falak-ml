# SPDX-License-Identifier: SUL-1.0
"""Check that saved Polars models give exactly the same forecasts."""

import datetime

import numpy as np
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import lag_transforms

pl = pytest.importorskip("polars")


def _panel(seed=0, days=140):
    """Return sales of six stores with a label that is planned ahead."""
    random = np.random.default_rng(seed)
    start = datetime.date(2025, 1, 1)
    dates = [start + datetime.timedelta(days=i) for i in range(days)]
    parts = []
    for store in range(6):
        promo = random.choice(["none", "sale"], size=days, p=[0.8, 0.2])
        season = 7 * np.sin(2 * np.pi * np.arange(days) / 7)
        level = 40 + random.normal(size=days).cumsum()
        parts.append(
            pl.DataFrame(
                {
                    "unique_id": f"s{store}",
                    "ds": dates,
                    "y": level + season + 9 * (promo == "sale"),
                    "promo": promo,
                    "known_at": start - datetime.timedelta(days=1),
                }
            )
        )
    return pl.concat(parts)


def _plan(panel, days=3):
    """Hide the last sales and keep their labels."""
    last = panel["ds"].max() - datetime.timedelta(days=days)
    return panel.with_columns(
        pl.when(pl.col("ds") <= last).then("y").alias("y")
    )


@pytest.mark.parametrize(
    "options",
    [
        {"rolling": (7, 28)},
        {"rolling": (7, 28), "scale": True},
        {"rolling": (7,), "scale": "robust"},
        {"lag_transforms": {1: [lag_transforms.ExpandingMean()]}},
        {"lag_transforms": {7: [lag_transforms.SeasonalRollingMean(7, 3)]}},
    ],
    ids=["rolling", "scaled", "robust", "expanding", "seasonal"],
)
def test_reopened_model_forecasts_the_same_numbers(options, tmp_path):
    for seed in range(3):
        fitted = forecast.fit_polars(
            _panel(seed).drop("promo", "known_at"),
            {"ridge": linear_model.Ridge()},
            horizon=3,
            lags=(1, 7),
            **options,
        )
        fitted.save(tmp_path / f"{seed}.falak")
        opened = type(fitted).load(tmp_path / f"{seed}.falak")
        assert opened.predict().equals(fitted.predict())


@pytest.mark.parametrize("options", [{}, {"max_history": 90}], ids=str)
def test_updated_model_forecasts_the_same_numbers(options, tmp_path):
    """New rows are stored apart until the file is written."""
    for seed in range(3):
        panel = _panel(seed).drop("promo", "known_at")
        first = panel["ds"].max() - datetime.timedelta(days=9)
        fitted = forecast.fit_polars(
            panel.filter(pl.col("ds") <= first),
            {"ridge": linear_model.Ridge()},
            horizon=3,
            lags=(1, 7),
            rolling=(7, 28),
            scale=True,
            **options,
        )
        fitted.update(panel.filter(pl.col("ds") > first))
        fitted.save(tmp_path / f"{seed}.falak")
        opened = type(fitted).load(tmp_path / f"{seed}.falak")
        assert opened.predict().equals(fitted.predict())


@pytest.mark.parametrize("scale", [False, True])
def test_reopened_labels_forecast_the_same_numbers(scale, tmp_path):
    for seed in range(3):
        fitted = forecast.fit_categorical_polars(
            _plan(_panel(seed)),
            {"ridge": linear_model.Ridge()},
            horizon=3,
            lags=(1, 7),
            rolling=(7, 28),
            scale=scale,
            known=("promo",),
            categorical=("promo",),
        )
        fitted.save(tmp_path / f"{seed}.falak")
        opened = type(fitted).load(tmp_path / f"{seed}.falak")
        assert opened.predict().equals(fitted.predict())


def test_reopened_blend_forecasts_the_same_numbers(tmp_path):
    run = forecast.polars_run(
        _plan(_panel()),
        {
            "ridge": linear_model.Ridge(),
            "stiff": linear_model.Ridge(alpha=300),
        },
        horizon=3,
        windows=5,
        step=3,
        lags=(1, 7),
        rolling=(7, 28),
        scale=True,
        known=("promo",),
        categorical=("promo",),
    )
    blend = run.blend(levels=(0.5, 0.8)).deploy()
    blend.save(tmp_path / "blend.falak")
    opened = forecast.PolarsRun.load_blend(tmp_path / "blend.falak")
    for levels, rows in [(None, 36), ((0.5,), 18), ((0.25, 0.7, 0.9), 54)]:
        expected = blend.predict(levels=levels)
        assert expected.height == rows
        assert opened.predict(levels=levels).equals(expected)
