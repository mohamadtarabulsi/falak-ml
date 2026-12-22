# SPDX-License-Identifier: SUL-1.0
"""Checks statistical forecasts that reuse parameters across origins."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import fit_statsforecast, probabilistic


def _data(size=60):
    t = np.arange(size, dtype=float)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=size),
            "y": 4 + np.cos(t / 3) + (t / 10) + np.sin(t / 2),
            "trend": t,
            "sale": (t % 5 == 1).astype(float),
            "known_at": pd.Timestamp("2025-12-01"),
        }
    )


def test_fitted_arima_matches_two_local_predict_and_forward_calls():
    models = pytest.importorskip("statsforecast.models")
    rows = _data()
    rows.loc[57:, "y"] = np.nan
    data = pd.concat(
        [rows.assign(unique_id="A"), rows.assign(unique_id="B", y=-rows.y)]
    ).sample(frac=1, random_state=10)
    known = ["sale", "trend"]
    fitted = fit_statsforecast(
        data[data.trend < 50],
        models.ARIMA(order=(0, 0, 0)),
        known=known,
        quantiles=[0.9, 0.1],
    )
    for length in (50, 57, 50):
        frame = data[data.trend < length + 3].copy()
        frame.loc[frame.trend >= length, "y"] = np.nan
        actual = fitted.predict(frame, horizon=3)
        for name, series in data.groupby("unique_id"):
            series = series.sort_values("ds")
            x = series[known].to_numpy()
            y = series.y.to_numpy()
            model = models.ARIMA(order=(0, 0, 0)).fit(y=y[:50], X=x[:50])
            if length == 50:
                ref = model.predict(h=3, X=x[50:53], level=[80])
            else:
                ref = model.forward(
                    y=y[:57], X=x[:57], X_future=x[57:], h=3, level=[80]
                )
            result = actual.loc[actual.unique_id == name]
            np.testing.assert_array_equal(result["quantile"], [0.9, 0.1] * 3)
            np.testing.assert_allclose(
                result.prediction.to_numpy().reshape(3, 2),
                np.column_stack([ref["hi-80"], ref["lo-80"]]),
            )


def test_autoets_forecasts_after_each_publication_without_refitting():
    models = pytest.importorskip("statsforecast.models")
    data = _data()
    model = models.AutoETS(season_length=4, model="ANN")
    fitted = fit_statsforecast(data.iloc[:54], model, quantiles=(0.1, 0.9))
    backtest = probabilistic(
        data, {"ets": fitted}, horizon=3, windows=2, step=3
    )
    ref = model.fit(y=data.y.to_numpy()[:54])
    assert len(backtest) == 12
    for length in (54, 57):
        if length == 54:
            expected = ref.predict(h=3, level=[80])
        else:
            expected = ref.forward(y=data.y.to_numpy()[:57], h=3, level=[80])
        sub = backtest.loc[backtest.ds.isin(data.ds[length : length + 3])]
        for q, key in ((0.1, "lo-80"), (0.9, "hi-80")):
            np.testing.assert_allclose(
                sub.loc[sub["quantile"] == q, "prediction"], expected[key]
            )


class _Local:
    """A deliberately stateful, single-use fit with no forward method."""

    uses_exog = True
    forecast = staticmethod(lambda: pytest.fail("unexpected retraining"))

    def fit(self, y, **_):
        self.last = y[-1]
        return self

    def predict(self, h):
        last, self.last = self.last, np.nan
        return {"mean": last + np.arange(1, h + 1)}


def test_strict_release_gap_is_forecast_then_trimmed():
    rows = _data()
    rows["available_at"] = rows.ds + pd.Timedelta(days=2)
    fitted = fit_statsforecast(rows, _Local())
    for _ in range(2):
        actual = fitted.predict(rows, horizon=2)
        assert actual.ds.iloc[0] == fitted.origin
        np.testing.assert_allclose(
            actual.prediction, rows.y.iloc[-3] + np.array([3, 4])
        )
    with pytest.raises(ValueError, match="forward"):
        fitted.predict(rows.drop(columns="available_at"), horizon=2)


def test_fit_rejects_earlier_forecasts_and_revised_history():
    rows = _data()
    fitted = fit_statsforecast(rows.iloc[:50], _Local(), known=["sale"])
    with pytest.raises(ValueError, match="before the fit"):
        prior = rows.iloc[:50].copy()
        prior.loc[49, "y"] = np.nan
        fitted.predict(prior, horizon=1)
    for column in ("y", "sale"):
        frame = rows.copy()
        frame.loc[0, column] += 1
        frame.loc[59, "y"] = np.nan
        with pytest.raises(ValueError, match="preserve"):
            fitted.predict(frame, horizon=1)
    rows.loc[59, "y"] = np.nan
    rows.loc[59, "known_at"] = rows.ds.iloc[59]
    with pytest.raises(ValueError, match="known_at"):
        fitted.predict(rows, horizon=1)
    with pytest.raises(ValueError, match="Frequency"):
        fitted(rows, rows, freq="h")
    with pytest.raises(ValueError, match="fitted columns"):
        fitted(rows, rows, freq="D")
    history = rows[["ds", "sale", "y"]].assign(unique_id="A")
    with pytest.raises(ValueError, match="Only history"):
        fitted(history, history, freq="D")


def test_model_must_fit_and_predict():
    estimator = SimpleNamespace(forecast=lambda: None)
    with pytest.raises(TypeError, match="fit"):
        fit_statsforecast(_data(), estimator)
    estimator.fit = lambda y: object()
    with pytest.raises(TypeError, match="predict"):
        fit_statsforecast(_data(), estimator)
