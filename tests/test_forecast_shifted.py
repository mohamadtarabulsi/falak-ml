# SPDX-License-Identifier: SUL-1.0
"""Check lead offsets, skipped inputs and actual forecast issue dates."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import persistence


def _series(freq="D"):
    dates = pd.date_range("2025-01-01", periods=60, freq=freq)
    return pd.DataFrame(
        {
            "ds": dates,
            "y": np.arange(60.0),
            "promo": np.arange(60.0) % 3,
            "known_at": dates.shift(-8),
        }
    )


def _model(strategy="direct"):
    return forecast.regression(strategy=strategy, lags=(1, 2))


def _evaluate(data, **kwargs):
    return forecast.regression_backtest(
        data, {"model": _model()}, horizon=2, output_chunk_shift=2, **kwargs
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_shift_matches_explicit_leads_and_survives_loading(tmp_path, strategy):
    data = _series()
    model = _model(strategy)
    shifted = forecast.preprocess_regression(
        data, model, horizon=2, output_chunk_shift=np.int64(2)
    )
    sparse = forecast.preprocess_regression(data, model, horizon=[3, 4])
    pd.testing.assert_frame_equal(shifted.to_frame(), sparse.to_frame())
    fitted = shifted.fit()
    predictions = fitted.predict()
    assert predictions["horizon"].tolist() == [3, 4]
    assert predictions["origin"].eq(pd.Timestamp("2025-03-02")).all()
    assert predictions["reference"].eq(59).all()
    assert predictions["ds"].tolist() == list(
        pd.date_range("2025-03-04", periods=2)
    )
    pd.testing.assert_frame_equal(predictions, sparse.fit().predict())
    path = tmp_path / "shifted.falak"
    persistence.save_regression(fitted, path)
    restored = persistence.load_regression(path)
    pd.testing.assert_frame_equal(predictions, restored.predict())
    pd.testing.assert_frame_equal(predictions.head(1), restored.predict(3))
    with pytest.raises(ValueError, match="No fitted leads"):
        restored.predict(2)
    with pytest.raises(ValueError, match="exceeds fitted"):
        restored.predict(5)


def test_calendar_grid_and_update_use_only_requested_future_features():
    data = _series(freq="MS")
    trained = forecast.fit_regression(
        data.iloc[:-1],
        _model(),
        horizon=2,
        output_chunk_shift=2,
        freq="MS",
        known=["promo"],
        known_by_horizon={4: []},
    )
    assert trained.make_future_dataframe()["ds"].tolist() == list(
        pd.date_range("2030-02-01", periods=2, freq="MS")
    )
    trained.update(data.tail(1))
    future = trained.make_future_dataframe()
    assert future["ds"].tolist() == list(
        pd.date_range("2030-03-01", periods=2, freq="MS")
    )
    future["promo"] = [2.0, np.nan]
    future["known_at"] = [pd.Timestamp("2029-12-31"), pd.NaT]
    assert trained.predict(future=future)["horizon"].tolist() == [3, 4]
    future.loc[0, "known_at"] = trained.origin
    with pytest.raises(ValueError, match="known_at"):
        trained.predict(future=future)


@pytest.mark.parametrize("refit", [True, False])
def test_rolling_origins_step_by_block_and_calibrate_released_errors(refit):
    data = _series()
    result = _evaluate(data, windows=3, refit=refit)
    table = result.predictions
    assert (
        table["origin"].tolist() == data["ds"].iloc[-8:-2:2].repeat(2).tolist()
    )
    assert table["horizon"].tolist() == [3, 4] * 3
    assert table["actual"].tolist() == list(range(54, 60))
    assert table["reference"].tolist() == [51, 51, 53, 53, 55, 55]
    assert table["n_calibration"].tolist() == [0, 0, 0, 0, 1, 1]
    assert set(result.fitted["horizon"]) == {3, 4}
    assert result.fitted["fold_origin"].nunique() == (3 if refit else 1)


def test_late_labels_and_skipped_covariates_do_not_affect_fit():
    data = _series()
    dates = pd.DatetimeIndex(data["ds"])
    data["available_at"] = dates.shift(2, freq="D")
    expected = _evaluate(data, known=["promo"], windows=1)
    assert expected.predictions["bridge"].tolist() == [2, 2]
    assert expected.predictions["horizon"].tolist() == [3, 4]
    assert set(expected.fitted["horizon"]) == {5, 6}
    skipped = data.index[-6:-2]
    data.loc[skipped, "y"] += 1000
    data.loc[skipped, "promo"] = np.nan
    data.loc[skipped, "known_at"] = pd.NaT
    changed = _evaluate(data, known=["promo"], windows=1)
    pd.testing.assert_frame_equal(expected.predictions, changed.predictions)
    pd.testing.assert_frame_equal(expected.fitted, changed.fitted)
    data.loc[data.index[-1], "known_at"] = dates[-4]
    with pytest.raises(ValueError, match="known_at"):
        _evaluate(data, known=["promo"], windows=1)
    selected = _evaluate(
        data, known=["promo"], known_by_horizon={4: []}, windows=1
    )
    assert selected.predictions["horizon"].tolist() == [3, 4]


def test_release_delay_changes_fitted_leads_but_not_scored_leads():
    data = _series()
    data["available_at"] = data["ds"]
    data.loc[data.index[-5], "available_at"] = data["ds"].iloc[-1]
    result = _evaluate(data, known=["promo"], windows=2, step=1)
    assert result.predictions["bridge"].tolist() == [0, 0, 1, 1]
    assert result.predictions["horizon"].tolist() == [3, 4, 3, 4]
    leads = result.fitted.groupby("fold_origin")["horizon"].apply(set)
    assert leads.tolist() == [{3, 4}, {4, 5}]
    with pytest.raises(ValueError, match="fresh fit"):
        _evaluate(data, windows=2, step=1, refit=False)


@pytest.mark.parametrize("bad", [True, -2, 0.0, np.timedelta64(1, "D")])
def test_shift_requires_nonnegative_integer(bad):
    with pytest.raises(ValueError, match="output_chunk_shift"):
        forecast.fit_regression(_series(), _model(), output_chunk_shift=bad)


def test_reject_ambiguous_leads_or_recursive_predictions():
    with pytest.raises(ValueError, match="integer horizon"):
        forecast.fit_regression(
            _series(), _model(), horizon=[1, 3], output_chunk_shift=2
        )
    with pytest.raises(ValueError, match="direct or stacked"):
        forecast.regression_backtest(
            _series(),
            {"model": _model("recursive")},
            horizon=2,
            windows=1,
            output_chunk_shift=2,
        )
    with pytest.raises(ValueError, match="Unfitted lead"):
        _evaluate(
            _series(), windows=1, known=["promo"], known_by_horizon={1: []}
        )
