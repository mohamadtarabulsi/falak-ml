# SPDX-License-Identifier: SUL-1.0
"""Exercise ID-aware early stopping across engines and panel backends."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _boosting_score
from falak_ml.forecast import _boosting_series
from falak_ml.forecast import _objective
from falak_ml.forecast import fit_boosted_cv
from falak_ml.forecast import fit_polars_boosted_cv


def _panel():
    """Supply two series with different levels and observation weights."""
    days = np.tile(np.arange(74), 2)
    store = np.repeat([1, 2], 74)
    data = pd.DataFrame(
        {
            "unique_id": np.where(store == 1, "north", "south"),
            "ds": pd.Timestamp("2023-01-01") + pd.to_timedelta(days, unit="D"),
            "y": (8 + 2 * np.sin(days / 4) + days % 7) * store,
            "importance": store + days % 3,
        }
    )
    data.loc[73, "importance"] = 0
    return data


def _fit(engine="lightgbm", polars=False, **kwargs):
    pytest.importorskip(engine)
    data = _panel()
    options = dict(
        windows=2,
        horizon=3,
        rounds=3,
        keep_predictions=True,
        **kwargs,
    )
    if polars:
        lib = pytest.importorskip("polars")
        lazy = lib.DataFrame(
            {name: series.to_numpy() for name, series in data.items()}
        ).lazy()
        return fit_polars_boosted_cv(lazy, engine, **options)
    return fit_boosted_cv(data, engine, **options)


def _pandas(data):
    return pd.DataFrame({name: data[name].to_numpy() for name in data.columns})


def _manual(rows, metric, leads):
    """Use independent, unscaled reductions for ordinary finite values."""
    scores, masses = [], []
    for _, group in rows.groupby("unique_id"):
        residual = group.actual - group.prediction
        if metric == "mape":
            values = abs(residual / group.actual)
        else:
            values = residual**2
        weights = None
        if leads is not None:
            weights = [leads[h - 1] for h in group.horizon]
        scores.append(np.average(values, weights=weights))
        masses.append(
            group.sample_weight.sum() if "sample_weight" in rows else 1
        )
    mean = np.average(scores, weights=masses)
    return np.sqrt(mean) if metric == "rmse" else mean


@pytest.mark.parametrize(
    "engine,polars,metric,weighted,leads",
    [
        ("lightgbm", False, "rmse", False, None),
        ("lightgbm", False, "mape", True, (3, 0, 1)),
        ("xgboost", False, "rmse", True, (1, 2, 4)),
        ("catboost", False, "mape", True, None),
        ("lightgbm", True, "rmse", True, None),
        ("xgboost", True, "mape", False, (1, 0, 3)),
    ],
)
def test_scores_from_retained_predictions(
    engine, polars, metric, weighted, leads
):
    """Independent nested reductions reproduce folds and round selection."""
    result = _fit(
        engine,
        polars,
        sample_weight="importance" if weighted else None,
        horizon_weight=leads,
        series_metric=metric,
        fold_weight=(2, 1),
    )
    rows = _pandas(result.stage_predictions)
    if weighted:
        assert (rows.sample_weight > 0).all()
        assert len(rows.loc[rows.unique_id == "south"]) > len(
            rows.loc[rows.unique_id == "north"]
        )
    field = f"validation_{metric}"
    losses = [
        _manual(frame, metric, leads)
        for _, frame in rows.groupby(["iteration", "origin"])
    ]
    expected = np.average(np.reshape(losses, (-1, 2)), weights=(2, 1), axis=1)
    np.testing.assert_allclose(result.folds[field], losses)
    np.testing.assert_allclose(result.history[field], expected)
    assert result.best_iteration == 1 + np.argmin(expected)
    if not polars:
        selected = rows.loc[rows.iteration == result.best_iteration]
        individual = [
            _manual(frame, metric, leads)
            for _, frame in selected.groupby(["origin", "horizon"])
        ]
        np.testing.assert_allclose(result.by_horizon[field], individual)


@pytest.mark.parametrize("polars", [True, False])
@pytest.mark.parametrize("weighted", [False, True])
def test_callback_alignment_and_defensive_copies(polars, weighted):
    """Use named IDs, dates and weights with an asymmetric business rule."""
    truth = _panel().set_index(["unique_id", "ds"])
    calls = []

    def cost(y, point, ids, dates, **kwargs):
        keys = pd.MultiIndex.from_arrays([ids, dates])
        expected = truth.loc[keys]
        np.testing.assert_allclose(y, expected.y)
        for value in (y, point, ids, dates):
            assert value.index.equals(pd.RangeIndex(len(y)))
        impact = np.where(ids == "north", 3.0, 1.0)
        if weighted:
            lead = (dates - dates.min()).dt.days + 1
            weights = kwargs.pop("weight_series")
            np.testing.assert_allclose(
                weights, expected.importance.to_numpy() * lead
            )
            impact *= weights.to_numpy()
            weights[:] = 0.0
        assert not kwargs
        loss = np.average(np.abs(y - point), weights=impact)
        calls.append(loss)
        ids[:] = "modified"
        dates[:] = pd.Timestamp("2000")
        y[:] = point[:] = 0.0
        return loss

    result = _fit(
        polars=polars,
        series_metric=cost,
        sample_weight="importance" if weighted else None,
        horizon_weight=(1, 2, 3) if weighted else None,
    )
    np.testing.assert_allclose(result.folds["validation_custom"], calls)
    assert len(calls) == 6
    np.testing.assert_allclose(
        result.history["validation_custom"], np.reshape(calls, (-1, 2)).mean(1)
    )
    rows = _pandas(result.stage_predictions)
    assert set(rows.unique_id) == {"north", "south"}
    assert (rows.ds.dt.year == 2023).all()
    assert (rows.actual > 0).all() and (rows.prediction > 0).all()
    if weighted:
        assert (rows.sample_weight > 0).all()
    if not polars:
        assert "validation_custom" not in result.by_horizon


@pytest.mark.parametrize(
    "options,match",
    [
        ({"series_metric": "unrecognized"}, "series_metric"),
        ({"series_metric": "mape", "metric": "smape"}, "either"),
        ({"series_metric": "rmse", "direction": True}, "direction"),
        ({"series_metric": lambda *args: np.inf}, "finite"),
        ({"metric": "mape"}, "series_metric='mape'"),
        ({"metric": "rmse"}, "series_metric='rmse'"),
    ],
)
def test_reject_invalid_combinations(options, match):
    with pytest.raises(ValueError, match=match):
        _fit(**options)


def _measure(actual, prediction, metric):
    data = pd.DataFrame(
        {
            "unique_id": ["a", "b"],
            "actual": actual,
            "prediction": prediction,
            "reference": 0.0,
            "sample_weight": 1e308,
        }
    )
    return _boosting_score.measure(
        data, _objective.Objective(), _boosting_series.SeriesLoss(metric)
    )[f"validation_{metric}"]


def test_safe_arithmetic():
    assert _measure(1e300, 0.0, "rmse") == 1e300
    assert _measure(1e-300, 0.0, "rmse") == 1e-300
    assert _measure(-2.0, -1.0, "mape") == 0.5
    assert _measure(-2.0, -2.0, "mape") == 0.0
    with pytest.raises(ValueError, match="nonzero"):
        _measure(0.0, 1.0, "mape")
    with pytest.raises(ValueError, match="numeric range"):
        _measure(1e-300, 1e300, "mape")
