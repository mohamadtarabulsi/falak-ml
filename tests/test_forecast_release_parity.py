# SPDX-License-Identifier: SUL-1.0
"""Checks publication cutoffs inside rolling and fitted training examples."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml import forecast


def _panel():
    """Delays a label on one series and a known feature on the other."""
    dates = pd.date_range("2025-01-01", periods=14)
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 14),
            "ds": list(dates) * 2,
            "y": np.arange(28, dtype=float) ** 2,
            "available_at": list(dates) * 2,
            "x": np.arange(28) + 100,
            "known_at": pd.Timestamp("2024-12-01"),
        }
    )
    frame.loc[frame.ds >= dates[12], "y"] = np.nan
    frame.loc[2, "available_at"] = dates[5]
    frame.loc[14 + 6, "known_at"] = dates[6]
    # Timely for lead one only. Publication exactly at origin is too late.
    frame.loc[14 + 8, "known_at"] = dates[7]
    return frame.sample(frac=1, random_state=24)


def _run(frame, model):
    return forecast.run(
        frame,
        {"m": model},
        horizon=2,
        windows=1,
        known=["x"],
        select=False,
        ensemble=False,
        level=None,
    )


class _Recorder(base.RegressorMixin, base.BaseEstimator):
    """Captures the exact matrices received by cloned estimators."""

    fits = []

    def fit(self, design, targets):
        self.fits.append((design.copy(), targets.copy()))
        return self

    def predict(self, design):
        return design[:, 0]


def _record(strategy="recursive"):
    """Returns a regressor that records the lag, feature and optional lead."""
    _Recorder.fits.clear()
    return forecast.regression(
        _Recorder(),
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        strategy=strategy,
    )


def _examples(frame, count, bridge=0):
    """Expands eligible training origins independently for each lead."""
    rows, labels = [], []
    for lead in range(1, 3 + bridge):
        for _, series in frame.sort_values("ds").groupby("unique_id"):
            data = list(series.itertuples())
            for stop in range(1, count - lead + 1):
                origin = data[stop + bridge].ds
                target = data[stop + lead - 1]
                if target.known_at >= origin:
                    continue
                if any(row.available_at >= origin for row in data[:stop]):
                    continue
                rows.append([data[stop - 1].y, target.x, lead])
                labels.append(target.y)
    return rows, labels


def test_stacked_training_uses_only_inputs_released_at_each_origin():
    """Check per-ID lag prefixes and target-date covariates inside each fit."""
    frame = _panel()
    _run(frame, _record("stacked"))
    for count, (design, labels) in zip((10, 12), _Recorder.fits, strict=True):
        expected, targets = _examples(frame, count)
        np.testing.assert_array_equal(design, expected)
        np.testing.assert_array_equal(labels, targets)


def test_delay_bridge_respects_each_simulated_release_cutoff():
    """A regular delay allows training, but later releases exclude examples."""
    frame = _panel()
    frame["available_at"] = frame.ds + pd.Timedelta(2, unit="D")
    frame.loc[2, "available_at"] = pd.Timestamp("2025-01-08")
    frame.loc[14 + 6, "known_at"] = pd.Timestamp("2025-01-09")
    result = forecast.predict(
        frame, {"m": _record("stacked")}, horizon=2, known=["x"]
    )
    assert result.bridge.eq(2).all()
    assert len(_Recorder.fits) == 1
    design, labels = _Recorder.fits[0]
    expected, targets = _examples(frame, 10, bridge=2)
    np.testing.assert_array_equal(design, expected)
    np.testing.assert_array_equal(labels, targets)


def test_explain_keeps_the_donor_release_for_delayed_features():
    """A value released on Jan 8 cannot be shifted into the Jan 8 example."""
    frame = _panel()
    frame.loc[14 + 6, "known_at"] = pd.Timestamp("2025-01-08")
    forecast.explain(
        frame,
        {"m": _record()},
        known=["x"],
        feature_groups={"campaign": ["x"]},
        horizon=2,
        windows=1,
    )
    assert len(_Recorder.fits) == 2
    shifted, _ = _Recorder.fits[1]
    # Shifted Jan 7 retains its own strict cutoff and Jan 8 its donor's.
    assert shifted[:, 1].tolist() == [
        100,
        101,
        105,
        106,
        107,
        108,
        114,
        115,
        116,
        117,
        118,
        121,
        122,
    ]


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_historical_and_live_predictions_match_fitted_model(strategy):
    """Use identical input histories for rolling and reusable models."""
    frame = _panel()
    model = forecast.regression(lags=(1, 2), windows=(2,), strategy=strategy)
    result = _run(frame, model)
    for rows in (result.backtest, result.future):
        history = frame[frame.ds < rows.origin.min()]
        future = frame.loc[
            frame.ds.isin(rows.ds), ["unique_id", "ds", "x", "known_at"]
        ]
        fitted = forecast.fit_regression(history, model, horizon=2, known=["x"])
        expected = fitted.predict(future=future)
        keys = ["unique_id", "ds"]
        np.testing.assert_allclose(
            rows.sort_values(keys).prediction,
            expected.sort_values(keys).prediction,
        )


def test_lead_without_eligible_training_rows_is_rejected():
    """A feature announced one day ahead is too late for lead two."""
    frame = _panel()
    frame["known_at"] = frame.ds - pd.Timedelta(1, unit="D")
    frame.loc[frame.ds.dt.day > 10, "known_at"] = pd.Timestamp("2024-12-01")
    model = forecast.regression(lags=(1,), windows=(), strategy="direct")
    with pytest.raises(ValueError, match="No training examples for lead 2"):
        _run(frame, model)


def test_differences_preserve_trimmed_label_release():
    """The first difference still depends on a delayed first observation."""
    frame = _panel()
    frame.loc[0, "available_at"] = pd.Timestamp("2025-01-07")
    _run(frame, forecast.transform(_record(), differences=1))
    design, _ = _Recorder.fits[0]
    # Series a starts on Jan 8. Series b starts on Jan 3 and skips Jan 7.
    assert design[:, 1].tolist() == [
        107,
        108,
        109,
        116,
        117,
        118,
        119,
        121,
        122,
        123,
    ]


def test_neural_validation_checks_trimmed_schedule():
    """A delayed validation feature must survive the differencing wrapper."""
    pytest.importorskip("torch")
    frame = _panel()
    model = forecast.neural(
        context=2, block_size=2, validation_windows=1, epochs=1
    )
    wrapped = forecast.transform(model, differences=1)
    forecast.predict(frame, {"m": wrapped}, horizon=2, known=["x"])
    frame.loc[frame.ds.dt.day == 12, "known_at"] = pd.Timestamp("2025-01-11")
    with pytest.raises(ValueError, match="known_at"):
        forecast.predict(frame, {"m": wrapped}, horizon=2, known=["x"])
