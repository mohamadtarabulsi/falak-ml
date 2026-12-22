# SPDX-License-Identifier: SUL-1.0
"""Check rolling quantile selection against independent full refits."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast


def _data(count=40):
    dates = pd.date_range("2025-01-01", periods=count)
    return pd.DataFrame({"ds": dates, "y": np.sin(np.arange(count))})


def _recipe(calls, *, fail_after=None):
    """Make changes on every call so a re-fit of the past is detectable."""

    def predict(history, future, *, freq):
        del freq
        calls.append(history.ds.max())
        if fail_after and len(calls) > fail_after:
            raise ValueError("Temporarily unavailable")
        return future[["unique_id", "ds"]].assign(
            prediction=float(len(calls)), quantile=0.5
        )

    return predict


def _fit(data, calls, **settings):
    return forecast.auto_quantiles(
        data,
        {"moving": _recipe(calls)},
        horizon=(1, 3),
        quantiles=(0.5,),
        windows=3,
        ensemble=False,
        **settings,
    )


def test_promote_issued_forecasts_without_backfilling_predictions():
    """An update costs only one new fit and never predicts the past twice."""
    data = _data()
    calls = []
    result = _fit(data.iloc[:-6], calls)
    original = result.validation.copy()
    assert len(calls) == 4
    first = result.advance(data.iloc[:-3])
    assert len(calls) == 5
    second = first.advance(data)
    assert len(calls) == 6
    expected = pd.concat(
        [result.future, first.future], ignore_index=True
    ).set_index("ds")
    actual = second.validation.set_index("ds")
    pd.testing.assert_series_equal(
        actual.loc[expected.index, "prediction"], expected.prediction
    )
    assert actual.origin.nunique() == 3
    assert second.future.prediction.eq(6).all()
    pd.testing.assert_frame_equal(original, result.validation)


@pytest.mark.parametrize("step", [1, 4])
def test_one_fresh_window_for_overlaps_and_gaps(step):
    """The newest held-out origin differs from the last issue date."""
    data = _data()
    calls = []
    result = _fit(data.iloc[:-step], calls, step=step)
    advanced = result.advance(data)
    assert len(calls) == 6
    assert set(advanced.validation.prediction) == {2.0, 3.0, 5.0}
    assert advanced.future.prediction.eq(6.0).all()
    assert calls[-2:] == [data.ds.iloc[-4], data.ds.iloc[-1]]


def test_release_bridge_and_delayed_outcome():
    """A newly released observation replaces its withheld value exactly once."""
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(1, "D")
    result = _fit(data.iloc[:-3], [])
    pending = data.ds.iloc[-4]
    data.loc[data.ds == pending, "y"] = 999.0
    assert pending not in result.validation.ds.to_list()
    updated = result.advance(data)
    assert updated.validation.loc[
        updated.validation.ds == pending, "actual"
    ].to_list() == [999.0]
    assert data.ds.max() not in updated.validation.ds.to_list()
    assert updated.future.bridge.eq(1).all()


def test_revisions_require_full_refresh():
    """Reject detected corrections before requesting any new predictions."""
    data = _data()
    calls = []
    result = _fit(data.iloc[:-3], calls)
    with pytest.raises(ValueError, match="exactly 3"):
        result.advance(data.iloc[:-1])
    with pytest.raises(ValueError, match="identifiers"):
        result.advance(data.assign(unique_id="new"))
    with pytest.raises(ValueError, match="training span"):
        result.advance(data.iloc[1:])
    changed = data.copy()
    changed.loc[0, "available_at"] = data.ds.max()
    changed["available_at"] = changed.available_at.fillna(data.ds)
    with pytest.raises(ValueError, match="training cutoff"):
        result.advance(changed)
    changed = data.copy()
    changed.loc[changed.ds == result.validation.ds.min(), "y"] = 123.0
    with pytest.raises(ValueError, match="validation evidence"):
        result.advance(changed)
    assert len(calls) == 4


def test_failed_recipe_drops_out_for_all_windows():
    """A failed live candidate cannot retain old scores or affect the blend."""
    data = _data()
    result = forecast.auto_quantiles(
        data.iloc[:-2],
        {"down": _recipe([], fail_after=2), "live": _recipe([])},
        horizon=2,
        quantiles=(0.5,),
        windows=1,
        ensemble=False,
        on_error="skip",
    )
    updated = result.advance(data)
    assert updated.model_names == ("live",)
    assert updated.failed_models().model.tolist() == ["down"]
    assert updated.validation.model.eq("live").all()
    assert updated.validation.prediction.eq(2).all()
    assert result.failed_models().empty


@pytest.mark.parametrize("step", [None, 1, 4])
def test_rolling_blend_matches_fresh_fit_after_save(step, tmp_path):
    """Check staggered series, calibration, ranking and new blend weights."""
    data = _data(78)
    data = pd.concat(
        [
            data.assign(unique_id="long"),
            data.iloc[25:].assign(unique_id="short", y=data.y + 2),
        ],
        ignore_index=True,
    )
    train = data[data.ds <= data.ds.max() - pd.Timedelta(step or 3, "D")]
    result = forecast.Predictor(
        3, horizon_weight=(1, 0, 2), metric="rmse", direction_penalty=10
    ).fit_quantiles(
        train,
        {
            "tree": forecast.forest_quantiles(
                estimator=ensemble.ExtraTreesRegressor(
                    n_estimators=3, random_state=7
                ),
                lags=(1, 2),
                windows=(),
            )
        },
        point_models={"day": forecast.seasonal(1)},
        windows=3,
        step=step,
        calibration_windows=7,
        rank_by="point",
        min_samples=1,
    )
    path = tmp_path / "updated.falak"
    result.save(path)
    saved = forecast.AutoQuantiles.load(path)
    updated = saved.advance(data)
    updated.save(path)
    restored = forecast.AutoQuantiles.load(path)
    fresh = result.refresh(data)
    assert "quantile_ensemble" in fresh.model_names
    for candidate in (updated, restored):
        pd.testing.assert_frame_equal(fresh.validation, candidate.validation)
        pd.testing.assert_frame_equal(fresh.leaderboard, candidate.leaderboard)
        pd.testing.assert_frame_equal(fresh.fits, candidate.fits)
        pd.testing.assert_frame_equal(fresh.future, candidate.future)
