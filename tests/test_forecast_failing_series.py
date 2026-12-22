# SPDX-License-Identifier: SUL-1.0
"""Check that a local model names the series that it cannot fit."""

import importlib
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _innovations

_HINT = (
    "For point forecasts, forecast.local_fallback(model) repeats recent "
    "values for such a series."
)
_DAYS = 28


def _panel(broken: np.ndarray) -> pd.DataFrame:
    """Two ordinary shops around one that has the given values."""
    time = np.arange(_DAYS)
    noise = np.random.default_rng(3).normal(size=(2, _DAYS))
    values = {
        "north": 40 + 0.3 * time + 5 * np.sin(time * 2 * np.pi / 7) + noise[0],
        "closed": np.asarray(broken, dtype=float),
        "south": 90 - 0.2 * time + noise[1],
    }
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.date_range("2025-03-03", periods=_DAYS),
                "y": y,
            }
        )
        for name, y in values.items()
    )


def _dip(day: int = 9) -> np.ndarray:
    values = 50.0 + np.arange(_DAYS)
    values[day] = 0.0
    return values


@pytest.mark.parametrize(
    ("name", "options", "broken", "reason"),
    [
        ("ets", {"code": "MAN"}, _dip(), "Multiplicative ETS needs"),
        (
            "four_theta",
            {"combination": "multiplicative", "period": 1},
            np.arange(_DAYS, 0, -1.0) ** 3,
            "Multiplicative combination requires",
        ),
        ("croston", {}, _dip() - 1, "Intermittent demand must be"),
        ("mfles", {"multiplicative": True}, _dip(), ".* positive"),
        ("auto_mfles", {"metric": "mape"}, _dip(-2), "MAPE requires nonzero"),
        (
            "auto_mfles",
            {"config": {"multiplicative": (True,)}},
            _dip(),
            "Multiplicative",
        ),
        ("decomposable", {"mode": "multiplicative"}, _dip(), "Multiplicative"),
    ],
)
def test_message_names_the_series(name, options, broken, reason) -> None:
    models = {"m": forecast.model(name, **options)}
    data = _panel(broken)
    with pytest.raises(ValueError, match=f"^Series 'closed': {reason}") as info:
        forecast.predict(data, models, horizon=3)
    # Falling back would hide a setting that does not suit the data.
    assert "local_fallback" not in str(info.value)
    others = data[data["unique_id"] != "closed"]
    assert len(forecast.predict(others, models, horizon=3)) == 6


def test_no_smoothing_fit_points_to_the_fallback(monkeypatch, caplog) -> None:
    """One series has no valid state for any parameters."""
    original = _innovations.ets_candidate

    def candidate(*args):
        rollout, initial, bounds = original(*args)

        def fragile(values, params, horizon, *rest, **options):
            # Only the closed shop reaches its largest value at the start.
            if values[0] == 1.0:
                raise ValueError("Invalid multiplicative state.")
            return rollout(values, params, horizon, *rest, **options)

        return fragile, initial, bounds

    monkeypatch.setattr(_innovations, "ets_candidate", candidate)
    broken = np.tile([9.0, 5, 6, 7, 1, 2, 3], _DAYS // 7)
    data = _panel(broken)
    model = forecast.model("ets")
    with pytest.raises(ValueError) as info:
        forecast.predict(data, {"m": model}, horizon=7)
    assert str(info.value) == (
        f"Series 'closed': No valid smoothing model. {_HINT}"
    )
    safe = forecast.local_fallback(model, period=7)
    rows = forecast.predict(data, {"m": safe}, horizon=7)
    result = rows.set_index("unique_id")["prediction"]
    assert result["closed"].tolist() == broken[:7].tolist()
    others = data[data["unique_id"] != "closed"]
    expected = forecast.predict(others, {"m": model}, horizon=7)
    np.testing.assert_array_equal(
        result[["north", "south"]], expected["prediction"]
    )
    assert "series 'closed'" in caplog.text and "NoFitError" in caplog.text


def test_constant_series_in_state_space_models() -> None:
    pytest.importorskip("statsmodels")
    data = _panel(np.full(_DAYS, 12.0))
    model = forecast.model("state_space_arima")
    with pytest.raises(ValueError) as info:
        forecast.predict(data, {"m": model}, horizon=2)
    assert str(info.value) == (
        "Series 'closed': Constant target or collinear model inputs. " + _HINT
    )
    rows = forecast.predict(
        data, {"m": forecast.local_fallback(model)}, horizon=2
    )
    assert (
        rows.query("unique_id == 'closed'")["prediction"].tolist() == [12] * 2
    )


def test_holt_winters_names_the_series_before_any_fit() -> None:
    pytest.importorskip("statsmodels")
    model = forecast.holt_winters(trend="mul")
    with pytest.raises(ValueError, match="^Series 'closed': Multiplicative co"):
        forecast.predict(_panel(_dip()), {"m": model}, horizon=2)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("kalman", "Numerically unstable Kalman forecast."),
        ("decomposable", "Numerical failure in calendar fit."),
        ("harmonic", "Harmonic forecast outside the finite number range."),
        ("four_theta", "FourTheta forecast exceeds numeric range."),
        ("mfles", "MFLES extrapolation exceeds numeric range."),
    ],
)
def test_numerical_failures_name_the_series(name, reason) -> None:
    """One trend grows past the largest float within the horizon."""
    broken = np.linspace(1e308, 1.79e308, _DAYS)
    model = forecast.model(name)
    data = _panel(broken)
    with pytest.raises(ValueError) as info:
        forecast.predict(data, {"m": model}, horizon=2)
    assert str(info.value) == f"Series 'closed': {reason} {_HINT}"
    rows = forecast.predict(
        data, {"m": forecast.local_fallback(model)}, horizon=2
    )
    last = rows.query("unique_id == 'closed'")["prediction"]
    assert last.tolist() == [broken[-1]] * 2


class _Provider:
    """Stands in for a StatsForecast model that rejects one series."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def forecast(self, y, h):
        if y[0] == 7:
            raise self.error
        return {"mean": np.full(h, y[-1])}


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (RuntimeError("No ARIMA model"), "No ARIMA model"),
        (np.linalg.LinAlgError("Singular matrix"), f"Singular matrix. {_HINT}"),
    ],
)
def test_outside_libraries_keep_their_exception_type(error, message) -> None:
    data = _panel(np.full(_DAYS, 7.0))
    models = {"m": forecast.statsforecast_model(_Provider(error))}
    with pytest.raises(type(error)) as info:
        forecast.predict(data, models, horizon=2)
    assert str(info.value) == f"Series 'closed': {message}"


def test_missing_package_is_not_blamed_on_a_series() -> None:
    model = _Provider(ImportError("Install the package"))
    data = _panel(np.full(_DAYS, 7.0))
    with pytest.raises(ImportError) as info:
        forecast.predict(
            data, {"m": forecast.statsforecast_model(model)}, horizon=2
        )
    assert info.value.args == ("Install the package",)


def test_numbered_series_in_a_direct_call() -> None:
    """predict turns numbers into text, but a recipe can get them as is."""
    data = _panel(-_dip())
    data["unique_id"] = data["unique_id"].map(
        {"north": 1, "closed": 2, "south": 3}
    )
    last = data["ds"] == data["ds"].max()
    with pytest.raises(ValueError, match="^Series '2': Intermittent demand"):
        forecast.model("croston")(
            data[~last], data.loc[last, ["unique_id", "ds"]], freq="D"
        )


def test_tbats_names_the_series(monkeypatch) -> None:
    class Estimator:
        """Repeats the last value, except for the closed shop."""

        def __init__(self, **options):
            self.options = options

        def fit(self, target):
            if target[0] == 7:
                raise ValueError("Too few distinct values")
            self.options["last"] = target[-1]
            return self

        def forecast(self, steps):
            return np.full(steps, self.options["last"])

    real = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: (
            types.SimpleNamespace(TBATS=Estimator)
            if name == "tbats"
            else real(name)
        ),
    )
    with pytest.raises(ValueError, match="^Series 'closed': Too few distinct"):
        forecast.predict(
            _panel(np.full(_DAYS, 7.0)),
            {"m": forecast.model("tbats")},
            horizon=2,
        )
