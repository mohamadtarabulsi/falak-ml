# SPDX-License-Identifier: SUL-1.0
"""Check native automatic tabular selection, fitting and deployment."""

import numpy as np
import pytest

from falak_ml import forecast
from falak_ml.forecast import polars_tuning

pl = pytest.importorskip("polars")


def _panel():
    steps = np.tile(np.arange(48), 2)
    return pl.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 48),
            "ds": steps,
            "y": np.sin(steps) + np.arange(96) / 24,
            "weight": steps + 1,
            "available_at": steps,
        }
    )


@pytest.mark.parametrize(
    "family",
    ["ridge", "linear", "lasso", "elastic_net", "random_forest", "extra_trees"],
)
def test_portable_candidates(tmp_path, family):
    """Check that every default learner fits weighted rows and round trips."""
    data = _panel()
    result = forecast.auto_polars(
        data.lazy(),
        horizon=1,
        freq=1,
        windows=1,
        families=[family],
        sample_weight="weight",
    )
    assert result.best_model == f"{family}_direct"
    assert result.leaderboard["n"].to_list() == [2]
    path = tmp_path / "model.falak"
    result.fitted.save(path)
    forecasted = result.fitted.predict()
    restored = forecast.PolarsFitted.load(path).predict()
    assert restored["prediction"].to_list() == pytest.approx(
        forecasted["prediction"].to_list()
    )


def test_seeded_search_and_holdout(monkeypatch):
    """Cross-check the CV panel against individually scored recipes."""

    def fail(*_args, **_kwargs):
        pytest.fail("Unexpected conversion to pandas")

    monkeypatch.setattr(pl.DataFrame, "to_pandas", fail)
    data = _panel()
    settings = dict(families=["ridge", "linear"], rounds=2, seed=7)
    common = dict(freq=1, horizon=[1, 3], windows=2, lags=(1, 2))
    result = forecast.auto_polars(
        data,
        holdout=1,
        configurations={"linear_direct": {"lags": (2,)}},
        direction_penalty=0.2,
        **common,
        **settings,
    )
    recipes = forecast.tabular_models(3, **settings)
    assert result.backtest["model"].unique(
        maintain_order=True
    ).to_list() == list(recipes)
    assert result.leaderboard.height == 12
    assert result.holdout["model"].to_list() == [result.best_model]
    assert result.holdout_predictions["ds"].min() > result.backtest["ds"].max()
    assert result.fitted.predict()["ds"].max() == 50
    for name in ["linear_direct", "ridge_stacked_2", "linear_recursive"]:
        recipe = recipes[name]
        options = (
            {**common, "lags": (2,)} if name == "linear_direct" else common
        )
        expected = forecast.polars_cv(
            data.filter(pl.col("ds") < 45),
            {name: recipe.estimator},
            strategy=recipe.strategy,
            include_reference=True,
            **options,
        )
        assert expected.equals(result.backtest.filter(pl.col("model") == name))


def test_incompatible_recursive_features():
    data = _panel().with_columns(
        known_at=pl.col("ds") - 1,
        price=pl.col("ds") % 3,
    )
    options = dict(
        horizon=2,
        windows=2,
        freq=1,
        families=["ridge"],
        known=["price"],
        known_by_horizon={1: ["price"], 2: []},
    )
    result = forecast.auto_polars(data, **options)
    assert sorted(result.leaderboard["model"].to_list()) == [
        "ridge_direct",
        "ridge_stacked",
    ]
    with pytest.raises(ValueError, match="strategies"):
        forecast.auto_polars(data, strategies=["recursive"], **options)
    with pytest.raises(ValueError, match="released"):
        forecast.auto_polars(
            data.with_columns(known_at=pl.col("ds")), **options
        )


@pytest.mark.parametrize(
    "options",
    [
        {"strategy": "direct"},
        {"models": {}},
        {"configurations": {"unknown": {}}},
        {"configurations": {"ridge_direct": {"strategy": "stacked"}}},
        {"configurations": {"ridge_direct": None}},
    ],
)
def test_reject_ambiguous_inputs(options):
    with pytest.raises(ValueError):
        forecast.auto_polars(_panel(), horizon=1, windows=1, freq=1, **options)


def test_reuse_designs_without_changing_selection(monkeypatch):
    """Batch shared inputs and keep budget checks between single candidates."""
    calls = []
    original = polars_tuning.polars_cv

    def logged(data, models, **kwargs):
        calls.append(list(models))
        return original(data, models, **kwargs)

    monkeypatch.setattr(polars_tuning, "polars_cv", logged)
    data = _panel()
    options = dict(
        horizon=2,
        windows=2,
        freq=1,
        families=["ridge", "linear"],
        strategies=["direct", "stacked"],
        configurations={"linear_stacked": {"lags": (2,)}},
    )
    grouped = forecast.auto_polars(data, **options)
    assert calls == [
        ["ridge_direct", "linear_direct"],
        ["ridge_stacked"],
        ["linear_stacked"],
    ]
    calls.clear()
    separate = forecast.auto_polars(data, patience=5, **options)
    assert len(calls) == 4
    assert separate.backtest.equals(grouped.backtest)
    assert separate.leaderboard.equals(grouped.leaderboard)
