# SPDX-License-Identifier: SUL-1.0
"""Run named forecasting candidates against a small multi-series panel."""

import importlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import catalog
from falak_ml.forecast import regression
from falak_ml.forecast import runner

_CHECKPOINTS = {
    "chronos",
    "timesfm",
    "toto",
    "patchtstfm",
    "t0",
    "timesfm3",
    "tirex",
    "tirex2",
    "toto1",
}


def _panel() -> pd.DataFrame:
    """Create two daily series at distinct levels."""
    dates = pd.date_range("2024-01-01", periods=70)
    trend = np.tile(0.2 * np.arange(70), 2)
    level = np.repeat([15.0, 35.0], 70)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["east", "west"], 70),
            "ds": dates.append(dates),
            "y": level + trend + np.random.default_rng(21).normal(size=140),
        }
    )


def test_discovery_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build every candidate with the engine imports disabled.

    Args:
        monkeypatch: Temporarily block optional engine imports.
    """
    original = importlib.import_module

    def guarded(name, *args, **kwargs):
        assert not name.startswith(("darts", "mlforecast"))
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", guarded)
    names = catalog.model_names()
    native = set(names)
    assert not any(key.startswith(("darts_", "mlforecast_")) for key in native)
    assert {"seasonal_mean", "pretrained", "gru", "ridge"} <= set(native)
    assert _CHECKPOINTS | {
        "varima",
        "kalman",
        "harmonic",
        "decomposable",
    } <= set(native)
    assert names == tuple(sorted(set(names)))
    for name in names:
        if name in {"timesfm3", "tirex"}:
            with pytest.raises(ValueError, match="license"):
                catalog.model(name)
            continue
        assert callable(catalog.model(name))


@pytest.mark.parametrize(
    "name",
    sorted(
        set(catalog.model_names()).difference(
            _CHECKPOINTS, catalog.NEURAL_MODELS
        )
    ),
)
# Prophet 1.6 calls pandas with an argument that pandas 3.1 deprecates.
@pytest.mark.filterwarnings("ignore:The inplace keyword")
def test_forecast(name: str) -> None:
    """Fit each CPU candidate and check dates, ID alignment and scale.

    Args:
        name: A candidate from the forecast catalog.
    """
    if name in {"sarimax", "varmax", "state_space_arima", "state_space_varima"}:
        pytest.importorskip("statsmodels")
    if name in ("bats", "tbats", "prophet"):
        pytest.importorskip("prophet" if name == "prophet" else "tbats")
    panel = _panel()
    if name in {"poisson", "hurdle", "negative_binomial"}:
        panel["y"] = panel["y"].round().astype(int)
    if name == "state_space_varima":
        # The default joint model assumes stationary levels without a trend.
        panel["y"] -= np.tile(0.2 * np.arange(70), 2)
    snapshot = panel.copy()
    result = runner.predict(panel, {name: catalog.model(name)}, horizon=3)
    pd.testing.assert_frame_equal(panel, snapshot)
    assert len(result) == 6
    dates = pd.date_range(panel.ds.max(), periods=4)[1:]
    for identifier in ("east", "west"):
        group = result[result.unique_id == identifier]
        assert list(group.ds) == list(dates)
        assert np.isfinite(group.prediction).all()
    means = result.groupby("unique_id").prediction.mean()
    if name == "zero":
        assert (result.prediction == 0).all()
    else:
        assert means["west"] > means["east"] + 10.0


@pytest.mark.parametrize(
    ("name", "default"),
    [
        ("ridge", regression),
    ],
)
def test_defaults(name: str, default) -> None:
    """Verify parity with the corresponding direct builder.

    Args:
        name: Catalog candidate.
        default: Equivalent constructor without the catalog.
    """
    expected = runner.predict(_panel(), {name: default()}, horizon=4)
    actual = runner.predict(_panel(), {name: catalog.model(name)}, horizon=4)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    ("name", "options"),
    [
        (
            "ridge",
            {
                "lags": (1,),
                "windows": (),
                "scale": False,
                "estimator_kwargs": {"alpha": 1e-8},
            },
        ),
    ],
)
def test_covariates(name: str, options: dict) -> None:
    """Learn future schedules from shuffled hourly series across two fits.

    Args:
        name: Model with known future covariates.
        options: Model arguments for the candidate.
    """
    dates = pd.date_range("2025-01-01", periods=40, freq="h")
    panel = _panel().iloc[:80].copy()
    panel["ds"] = dates.append(dates)
    panel["unique_id"] = np.repeat(["a", "b"], 40)
    panel["schedule"] = np.random.default_rng(5).normal(size=80)
    future = panel[panel.ds >= dates[-4]].drop(columns="y").iloc[::-1]
    history = panel[panel.ds < dates[-4]].sample(frac=1, random_state=5)
    model = catalog.model(name, **options)
    for slope in [5.0, -3.0]:
        history["y"] = 31.0 + slope * history.schedule
        result = model(history, future, freq="h")
        keys = ["unique_id", "ds"]
        pd.testing.assert_frame_equal(
            result[keys], future[keys].reset_index(drop=True)
        )
        np.testing.assert_allclose(
            result.prediction, 31.0 + slope * future.schedule, atol=1e-6
        )


def test_boosting_never_holds_out_random_dates() -> None:
    """Scikit-learn stops early by itself above 10,000 rows."""
    options = {"max_iter": 20, "n_iter_no_change": 2}
    recipe = catalog.model("hist_boosting", estimator_kwargs=options)
    rng = np.random.default_rng(0)
    inputs, noise = rng.normal(size=(10_050, 1)), rng.normal(size=10_050)
    assert recipe.estimator.fit(inputs, noise).n_iter_ == 20


def test_native_options() -> None:
    """Recognize the native cycle and pass custom estimator settings."""
    data = _panel()
    models = {
        "repeat": catalog.model("seasonal", period=1),
        "ridge": catalog.model(
            "ridge", strategy="direct", estimator_kwargs={"alpha": 10}
        ),
    }
    result = runner.predict(data, models, horizon=3)
    repeated = result[result.model == "repeat"]
    expected = data.groupby("unique_id").y.last()
    np.testing.assert_allclose(
        repeated.prediction, repeated.unique_id.map(expected)
    )
    assert (result.model == "ridge").sum() == 6


@pytest.mark.parametrize(
    ("name", "kwargs", "error", "message"),
    [
        ("unknown", {}, ValueError, "Unknown model"),
        ([], {}, ValueError, "Unknown model"),
        ("forest", {"estimator_kwargs": {"mistake": 1}}, TypeError, "mistake"),
    ],
)
def test_invalid_options(name, kwargs, error, message) -> None:
    """Reject unknown names, inappropriate flags and malformed options.

    Args:
        name: Requested model.
        kwargs: Options for model().
        error: Expected exception.
        message: Distinguishing part of the message.
    """
    with pytest.raises(error, match=message):
        catalog.model(name, **kwargs)
