# SPDX-License-Identifier: SUL-1.0
"""Exercise selection, deployment and updates for compact quantile runs."""

import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=36), "y": 1.0}
    )


def _custom(value):
    def predict(history, future, *, freq):
        del history, freq
        if value is None:
            raise ValueError("Unavailable")
        return future[["unique_id", "ds"]].assign(
            prediction=value, quantile=0.5
        )

    return predict


def _fit(**settings):
    return forecast.auto_quantiles(
        _data().iloc[:-2],
        {"low": _custom(0.0), "high": _custom(2.0)},
        horizon=2,
        windows=3,
        quantiles=(0.5,),
        **settings,
    )


def test_save_winner_without_nonportable_challenger(tmp_path):
    """Dropping a custom recipe enables data-only deployment and updates."""
    data = _data()
    train = data.iloc[:-2]
    result = forecast.Predictor(2, metric="rmse").fit_quantiles(
        train,
        models={"unused": _custom(100.0)},
        point_models={"local": forecast.seasonal(1)},
        windows=3,
        rank_by="point",
        quantiles=(0.5,),
    )
    path = tmp_path / "compact.falak"
    with pytest.raises(ValueError, match="Model 'unused' cannot"):
        result.save(path, data_only=True)
    compact = result.compact()
    assert compact.model_names == ("local",)
    assert result.model_best == compact.model_best
    pd.testing.assert_frame_equal(compact.future, result.future)
    compact.save(path)
    restored = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(restored.leaderboard, compact.leaderboard)
    pd.testing.assert_frame_equal(restored.future, compact.future)
    pd.testing.assert_frame_equal(
        restored.advance(data).future, compact.refresh(data).future
    )
    assert "unused" in result.model_names


def test_keep_dependencies_when_blend_wins():
    """The blend can still issue future forecasts from all its inputs."""
    result = _fit()
    assert result.model_best == "quantile_ensemble"
    compact = result.compact()
    assert compact.model_names == result.model_names
    pd.testing.assert_frame_equal(compact.fits, result.fits)
    pd.testing.assert_frame_equal(compact.validation, result.validation)
    pd.testing.assert_frame_equal(
        compact.predict_quantiles(_data()), result.predict_quantiles(_data())
    )
    compact.leaderboard.loc[0, "model"] = "changed"
    assert result.leaderboard.loc[0, "model"] != "changed"


def test_choose_alternatives_and_preserve_original_tie_order():
    """Removing the blend reranks the candidates, keeping ties stable."""
    result = _fit()
    compact = result.compact(["high", "low"])
    assert compact.model_names == ("low", "high")
    assert compact.model_best == "low"
    assert compact.fits.empty
    assert compact.advance(_data()).model_names == compact.model_names
    alternative = compact.compact("high")
    assert alternative.model_best == "high"
    assert alternative.validation.model.eq("high").all()
    pd.testing.assert_frame_equal(
        alternative.future, result.predict_quantiles(model="high")
    )


def test_only_keep_successful_recipes_and_drop_stale_search_reports():
    """Failure policy survives while old diagnostics remain with the search."""
    result = forecast.auto_quantiles(
        _data().iloc[:-2],
        {"bad": _custom(None), "good": _custom(1.0)},
        quantiles=(0.5,),
        horizon=2,
        windows=3,
        on_error="skip",
        patience=1,
    )
    compact = result.compact()
    assert compact.search is None
    assert compact.failed_models().empty
    assert result.search is not None
    assert not result.failed_models().empty
    assert compact.advance(_data()).model_names == ("good",)


@pytest.mark.parametrize("models", [[], "missing", ("low", "low")])
def test_invalid_choices(models):
    with pytest.raises(ValueError, match="model"):
        _fit().compact(models)
