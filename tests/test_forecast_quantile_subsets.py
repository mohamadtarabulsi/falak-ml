# SPDX-License-Identifier: SUL-1.0
"""Check quantile model subsets, dependency sharing and archived diagnostics."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_REQUEST = ("quantile_ensemble", "left")


def _recipe(name, value, calls):
    def predict(history, future, *, freq):
        del history, freq
        calls.append(name)
        return pd.concat(
            [
                future[["unique_id", "ds"]].assign(prediction=value, quantile=q)
                for q in (0.1, 0.5, 0.9)
            ],
            ignore_index=True,
        )

    return predict


def _fit():
    dates = pd.date_range("2025-01-01", periods=20)
    data = pd.DataFrame(
        {"ds": dates, "y": 2.0, "available_at": dates + pd.Timedelta(1, "D")}
    )
    calls = []
    models = {
        "left": _recipe("left", 1.0, calls),
        "right": _recipe("right", 4.0, calls),
    }
    result = forecast.auto_quantiles(
        data, models, horizon=(1, 3), windows=4, step=1, min_samples=1
    )
    calls.clear()
    return data, calls, result


def test_shared_ensemble_dependencies():
    """Each required recipe runs once regardless of the request order."""
    data, calls, result = _fit()
    singles = pd.concat(
        [result.predict_quantiles(model=name) for name in _REQUEST],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(
        singles, result.predict_quantiles(models=_REQUEST)
    )
    assert not calls
    pd.testing.assert_frame_equal(
        singles, result.predict_quantiles(data, models=_REQUEST)
    )
    assert calls == ["left", "right"]
    calls.clear()
    rows = result.predict(data, models="left")
    assert rows.model.unique().tolist() == ["left"]
    assert rows.prediction.eq(1).all()
    assert calls == ["left"]
    calls.clear()
    medians = result.predict(data, models=("right", "left"))
    assert medians.model.tolist() == ["right", "right", "left", "left"]
    assert sorted(calls) == ["left", "right"]


def test_validation_replays_out_of_fold_predictions():
    """Later weights and edits to public reports cannot affect diagnostics."""
    _, calls, result = _fit()
    result.validation["prediction"] = -99.0
    rows = result.validation_predictions(models=_REQUEST)
    assert tuple(rows.model.unique()) == _REQUEST
    assert (rows.available_at < result.future.origin.iat[0]).all()
    assert rows.prediction.iat[0] == pytest.approx(2.5)
    np.testing.assert_allclose(result.future.prediction, 2.0)
    pd.testing.assert_frame_equal(
        result.validation_scores(), result.leaderboard
    )
    scores = result.validation_scores(models="left", by=("horizon",))
    assert scores.model.eq("left").all()
    assert dict(zip(scores.horizon, scores.n)) == {1: 4, 3: 3}
    assert not calls


def test_holdout_subset_and_releases():
    """Scoring matches outcomes by key and never calls a model on holdout."""
    _, calls, result = _fit()
    labels = result.future[["unique_id", "ds"]].drop_duplicates().assign(y=2.0)
    rows = result.predictions(labels.iloc[::-1], models=_REQUEST)
    assert tuple(rows.model.unique()) == _REQUEST
    assert rows.actual.eq(2).all()
    scores = result.evaluate(
        labels, models=_REQUEST, by=("unique_id", "horizon")
    )
    assert set(scores.model) == set(_REQUEST)
    assert len(scores) == 4
    assert scores.loc[scores.model == "left", "pinball"].eq(0.5).all()
    with pytest.raises(ValueError, match="released"):
        result.evaluate(labels, models="left", as_of=labels.ds.max())
    assert not calls


def test_invalid_subsets_rejected_before_prediction():
    """The single name and plural API are mutually exclusive."""
    data, calls, result = _fit()
    with pytest.raises(ValueError, match="either model or models"):
        result.predict(data, model="left", models=("right",))
    for bad in ([], {"left"}, ["left", "left"], "absent", [1]):
        with pytest.raises(ValueError, match="Expected"):
            result.predict_quantiles(data, models=bad)
        with pytest.raises(ValueError, match="Expected"):
            result.validation_scores(models=bad)
    assert not calls


def test_archive_recovers_direction_and_horizon_objective(tmp_path):
    """Subsets preserve the original ranking and excluded leads after load."""
    dates = pd.date_range("2025-01-01", periods=60)
    data = pd.DataFrame({"ds": dates, "y": np.sin(np.arange(60))})
    result = forecast.Predictor(
        3, horizon_weight=(1, 0, 2), metric="rmse", direction_penalty=10
    ).fit_quantiles(
        data,
        {},
        point_models={
            "left": forecast.seasonal(1),
            "right": forecast.seasonal(4),
        },
        windows=3,
        calibration_windows=10,
        rank_by="point",
        min_samples=1,
    )
    path = tmp_path / "subset.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(
        restored.predict_quantiles(data, models=_REQUEST),
        result.predict_quantiles(models=_REQUEST),
    )
    pd.testing.assert_frame_equal(
        restored.validation_scores(models=_REQUEST),
        result.leaderboard.loc[
            result.leaderboard.model.isin(_REQUEST)
        ].reset_index(drop=True),
    )
    scores = restored.validation_scores(models="left", by=("horizon",))
    assert set(scores.horizon) == {1, 3}
    assert scores.loss.ge(scores.rmse).all()
