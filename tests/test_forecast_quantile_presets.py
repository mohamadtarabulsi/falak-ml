# SPDX-License-Identifier: SUL-1.0
"""The boosted presets stay quick on long data without losing accuracy."""

import collections
import functools

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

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


@pytest.fixture(name="sizes")
def _sizes(monkeypatch):
    """Notes how many rows every boosted model learns from."""
    trees = ensemble.HistGradientBoostingRegressor
    fit, sizes = trees.fit, []

    @functools.wraps(fit)
    def counted(self, rows, *args, **kwargs):
        sizes.append(len(rows))
        return fit(self, rows, *args, **kwargs)

    monkeypatch.setattr(trees, "fit", counted)
    return sizes


def _lineup(preset, data, horizon):
    options = dict(freq="h", known=(), horizon=range(1, horizon + 1))
    return candidates.lineup(None, _LEVELS, preset, options=options, data=data)


def _forecast(data, model, horizon):
    return forecast.probabilistic(
        data, {"model": model}, horizon=horizon, windows=1, freq="h"
    )


@pytest.mark.parametrize(
    ("name", "limit", "models"),
    [("direct", 20_000, 9), ("stacked", 100_000, 3), ("recursive", 20_000, 3)],
)
def test_a_long_series_adds_no_rows_beyond_the_limit(
    sizes, name, limit, models
):
    data = _panel(1, 50_000)
    _forecast(data, _lineup("all", data, 3)[name], 3)
    assert sizes == [limit] * models


@pytest.mark.parametrize("name", ["direct", "stacked", "recursive"])
@pytest.mark.parametrize("weight", [None, "weight"])
def test_a_limit_also_holds_for_weighted_rows(sizes, name, weight):
    limit = forecast.TrainingBudget(max_num_samples=50)
    recipe = _lineup("all", _panel(1, 30), 2)[name]
    model = forecast.quantile_regression(
        _LEVELS,
        strategy=name,
        estimator_factory=lambda level: next(
            item.estimator
            for item in recipe.models
            if item.estimator.quantile == level
        ),
        training_budget=limit,
    )
    data = _panel(2, 90)
    if weight:
        data[weight] = 1.0
    forecast.Predictor(2, freq="h", sample_weight=weight).fit_quantiles(
        data, {"model": model}, quantiles=_LEVELS, windows=1
    )
    assert sizes and set(sizes) == {50}


def test_a_short_series_is_learned_from_every_row(sizes):
    data = _panel(2, 100)
    models = _lineup("boosted", data, 2)
    _forecast(data, models["direct"], 2)
    # The last 2 of 100 dates are held out, and features need 7 earlier ones.
    assert sizes == [2 * 91, 2 * 90] * 3
    sizes.clear()
    _forecast(data, models["stacked"], 2)
    assert sizes == [2 * (91 + 90)] * 3


def test_presets_are_as_accurate_as_full_trees():
    data = _panel(4, 120)
    presets = _lineup("boosted", data, 8)
    losses = {}
    for strategy, preset in presets.items():
        full = forecast.quantile_regression(_LEVELS, strategy=strategy)
        for name, model in (("preset", preset), ("full", full)):
            rows = _forecast(data, model, 8)
            error, level = rows["actual"] - rows["prediction"], rows["quantile"]
            loss = np.maximum(level * error, (level - 1) * error)
            losses[strategy, name] = loss.mean()
        assert losses[strategy, "preset"] < 1.03 * losses[strategy, "full"]


@pytest.mark.parametrize(("leads", "name"), [(48, "direct"), (49, "stacked")])
def test_best_pools_the_leads_of_a_long_horizon(leads, name):
    models = _lineup("best", _panel(1, 90), leads)
    assert {"direct", "stacked"} & models.keys() == {name}


def test_best_uses_the_quick_trees(sizes):
    data = _panel(1, 400)
    forecast.auto_quantiles(
        data, preset="best", horizon=2, freq="h", windows=1, quantiles=(0.5,)
    )
    assert len(sizes) == 6 and max(sizes) < 400


def test_weights_and_saved_files_keep_the_same_model(tmp_path, sizes):
    data = _panel(2, 420)
    options = dict(quantiles=(0.2, 0.8), windows=1, ensemble=False)
    plain = forecast.Predictor(6, freq="h").fit_quantiles(data, **options)
    usual = collections.Counter(sizes)
    sizes.clear()
    result = forecast.Predictor(
        6, freq="h", sample_weight="weight"
    ).fit_quantiles(data.assign(weight=1.0), **options)
    # The masked model knows no weights, so it isn't compared.
    assert collections.Counter(sizes) < usual
    models = set(plain.leaderboard["model"])
    assert models - set(result.leaderboard["model"]) == {"masked"}
    path = tmp_path / "ranges"
    result.save(path, data_only=True)
    loaded = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(loaded.future, result.future)
    later = _panel(2, 430).assign(weight=1.0)
    pd.testing.assert_frame_equal(
        loaded.predict_quantiles(later), result.predict_quantiles(later)
    )


def test_the_masked_model_skips_a_season_it_cannot_know():
    """Weeks of half a year hold no yearly cycle, days hold a weekly one."""
    # pylint: disable=protected-access
    for freq, size, calendar in (
        ("W", 30, False),
        ("W", 80, True),
        ("D", 80, 1),
    ):
        data = pd.DataFrame(
            {
                "unique_id": "a",
                "ds": pd.date_range("2025-01-05", periods=size, freq=freq),
                "y": np.arange(size) % 9.0,
            }
        )
        options = dict(freq=freq, known=(), horizon=range(1, 4))
        models = candidates.lineup(None, _LEVELS, options=options, data=data)
        model = models["masked"].model.models[0]
        assert model.calendar == calendar
        assert set(range(1, 17)) <= set(model.lags)
