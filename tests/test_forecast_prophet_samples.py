# SPDX-License-Identifier: SUL-1.0
"""Verify Prophet path identity, distribution reductions and RNG isolation."""

import subprocess

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _prophet_draws
from falak_ml.forecast import classical


def _data():
    """Make two series with the same regressors on a shuffled date grid."""
    days = pd.date_range("2025-01-01 05:21", periods=43)
    t = np.arange(len(days))
    frame = pd.DataFrame(
        {
            "ds": days,
            "y": 10 + t / 11 + np.cos(2 * np.pi * t / 7) + np.sin(t),
            "promo": t % 9 == 0,
        }
    ).astype({"promo": float})
    panel = pd.concat([frame.assign(unique_id=i) for i in ("b", "a")])
    panel = panel.sample(frac=1, random_state=9)
    return panel[panel.ds < days[40]], panel[panel.ds >= days[40]].drop(
        columns="y"
    )


def test_direct_draws(tmp_path, monkeypatch):
    """Match the direct simulator without altering host NumPy state."""
    provider = pytest.importorskip("prophet")
    history, future = _data()
    monkeypatch.chdir(tmp_path)
    settings = dict(n_changepoints=3, yearly_seasonality=False)
    season = {"name": "other", "period": 5, "fourier_order": 1}
    model = classical.prophet_samples(
        num_samples=11,
        seed=17,
        seasonalities=(season,),
        country="US",
        **settings,
    )
    state = np.random.get_state()
    result = model(history, future, freq="D")
    np.testing.assert_equal(np.random.get_state(), state)
    pd.testing.assert_frame_equal(
        result.iloc[::11, :2].reset_index(drop=True),
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    try:
        np.random.seed(17)
        for name, frame in history.groupby("unique_id"):
            reference = provider.Prophet(uncertainty_samples=11, **settings)
            reference.add_country_holidays(country_name="US")
            reference.add_seasonality(**season)
            reference.add_regressor("promo")
            reference.fit(
                frame.sort_values("ds").drop(columns="unique_id"), seed=17
            )
            grid = future[future.unique_id == name].sort_values("ds")
            expected = reference.predictive_samples(
                grid.drop(columns="unique_id")
            )
            observed = result[result.unique_id == name].pivot(
                index="ds", columns="sample", values="prediction"
            )
            np.testing.assert_allclose(observed, expected["yhat"], atol=1e-9)
    finally:
        np.random.set_state(state)


def test_delay_quantiles():
    """Score just the final lead after an imposed two-day publication lag."""
    pytest.importorskip("prophet")
    history, future = _data()
    full = pd.concat([history, future.assign(y=1e6)])
    full = full[full.unique_id == "a"].drop(columns="promo")
    full["available_at"] = full.ds + pd.Timedelta(days=2)
    model = classical.prophet_samples(num_samples=10, seed=41)
    raw = forecast.probabilistic(full, {"p": model}, horizon=1, windows=1)
    reduced = classical.prophet_samples(
        num_samples=10, quantiles=[0.1, 0.9], seed=41
    )
    expected = reduced(
        history[history.unique_id == "a"].drop(columns="promo"),
        future[future.unique_id == "a"].drop(columns="promo"),
        freq="D",
    )
    final = expected[expected.ds == expected.ds.max()]
    np.testing.assert_allclose(
        np.quantile(raw.prediction, [0.1, 0.9]), final.prediction
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"num_samples": 0},
        {"mcmc_samples": 10},
        {"uncertainty_samples": 10},
        {"seed": 0},
        {"seed": 2**32},
        {"quantiles": [0, 0.5]},
    ],
)
def test_settings(settings):
    """Reject ambiguous count and prior settings before loading Prophet."""
    with pytest.raises(ValueError):
        classical.prophet_samples(**settings)


def test_failed_worker(monkeypatch):
    """Give a clear exception if the simulation process exits unexpectedly."""
    pytest.importorskip("prophet")
    failure = subprocess.CompletedProcess([], 2, stderr=b"bad request")
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: failure)
    with pytest.raises(RuntimeError, match="bad request"):
        _prophet_draws.draw([], 1)
