# SPDX-License-Identifier: SUL-1.0
"""Compares classical point forecasts with direct estimator calls."""

import sys
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _tbats_search
from falak_ml.forecast import classical


def _data(length=42, names=("A", "B"), *, known=False):
    """Make two differently scaled series with independently shuffled rows."""
    dates = pd.date_range("2024-03-01", periods=length + 3)
    t = np.arange(len(dates))
    values = 7 + 0.2 * t + np.sin(t * np.pi * 2 / 7) + np.cos(t * 0.3)
    panel = pd.concat(
        [
            pd.DataFrame({"unique_id": name, "ds": dates, "y": values * i})
            for i, name in enumerate(names, 1)
        ],
        ignore_index=True,
    )
    if known:
        panel["campaign"] = panel["ds"].dt.day % 3
    history = panel.loc[panel.ds < dates[length]]
    future = panel.loc[panel.ds >= dates[length]].drop(columns="y")
    return (
        history.sample(frac=1, random_state=1),
        future.sample(frac=1, random_state=2),
    )


@pytest.mark.parametrize("family", ["BATS", "TBATS"])
def test_original_bats(family):
    """Compare a seasonal cycle and a fractional trigonometric period."""
    original = getattr(pytest.importorskip("tbats"), family)
    periods = [7.5] if family == "TBATS" else [7]
    settings = dict(use_box_cox=False, use_arma_errors=False, use_trend=False)
    history, future = _data()
    # Fractions always go to the tbats package.
    make = getattr(forecast, family.lower())
    result = make(periods, **settings)(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result.drop(columns="prediction"), future.reset_index(drop=True)
    )
    for name, frame in history.groupby("unique_id"):
        y = frame.sort_values("ds")["y"].to_numpy()
        expected = (
            original(seasonal_periods=periods, n_jobs=1, **settings)
            .fit(y)
            .forecast(3)
        )
        actual = result[result.unique_id == name].sort_values("ds")
        np.testing.assert_allclose(actual.prediction, expected, atol=1e-8)


# Prophet 1.6 calls pandas with an argument that pandas 3.1 deprecates.
@pytest.mark.filterwarnings("ignore:The inplace keyword")
def test_original_prophet():
    """Use a known driver, holidays and a custom period in both fits."""
    provider = pytest.importorskip("prophet")
    season = {"name": "cycle", "period": 5, "fourier_order": 2}
    setting = {"yearly_seasonality": False, "n_changepoints": 3}
    history, future = _data(60, known=True)
    model = forecast.prophet(
        country="US", seasonalities=[season], seed=42, **setting
    )
    season["period"] = 6
    result = model(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result.drop(columns="prediction"),
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    for name, frame in history.groupby("unique_id"):
        original = provider.Prophet(uncertainty_samples=0, **setting)
        original.add_country_holidays(country_name="US")
        original.add_seasonality(name="cycle", period=5, fourier_order=2)
        original.add_regressor("campaign")
        original.fit(frame.sort_values("ds").drop(columns="unique_id"), seed=42)
        drivers = future.loc[future.unique_id == name].sort_values("ds")
        expected = original.predict(drivers.drop(columns="unique_id"))
        actual = result[result.unique_id == name].sort_values("ds")
        np.testing.assert_allclose(actual.prediction, expected.yhat, atol=1e-8)


# Prophet 1.6 calls pandas with an argument that pandas 3.1 deprecates.
@pytest.mark.filterwarnings("ignore:The inplace keyword")
def test_logistic_capacity():
    """Ensure future capacities go to the logistic trend, not a regressor."""
    pytest.importorskip("prophet")
    history, future = _data(24, ("A",))
    model = forecast.prophet(growth="logistic", weekly_seasonality=False)
    values = model(
        history.assign(cap=25, floor=0),
        future.assign(cap=25, floor=0),
        freq="D",
    )
    assert values["prediction"].between(0, 25).all()


@pytest.mark.parametrize(
    "options",
    [
        {"country": ""},
        {"uncertainty_samples": 2},
        {"mcmc_samples": 5},
        {"seed": False},
        {"seasonalities": "daily"},
        {"seasonalities": [{}]},
    ],
)
def test_invalid_prophet_settings(options):
    """Fail before importing any optional package."""
    with pytest.raises(ValueError):
        forecast.prophet(**options)


@pytest.mark.parametrize(
    "cycles", ["weekly", {"name": "w", "period": 7}, [{"name": "w"}]]
)
def test_seasonality_message(cycles):
    """Say what to pass instead of a name or an incomplete cycle."""
    with pytest.raises(ValueError, match="list of dict.*weekly_seasonality"):
        forecast.prophet(seasonalities=cycles)


@pytest.mark.parametrize(
    "options",
    [
        {"periods": [2.5]},
        {"periods": 7},
        {"periods": [np.nan]},
        {"periods": [7, 7]},
        {"periods": [True]},
        {"periods": np.array(4)},
        {"n_jobs": 0},
        {"seasonal_periods": [7]},
    ],
)
def test_invalid_bats_settings(options):
    """Block ignored, duplicated or truncated cycles."""
    with pytest.raises(ValueError):
        forecast.bats(**options)


@pytest.mark.parametrize(
    "model", [forecast.bats(), forecast.tbats(), forecast.prophet()]
)
def test_short_history(model):
    """One value is insufficient to estimate dynamics."""
    with pytest.raises(ValueError, match="at least two"):
        model(*_data(1), freq="D")


def test_unsupported_features():
    """Check features before asking a provider to fit."""
    history, future = _data(known=True)
    with pytest.raises(ValueError, match="cap column .* known="):
        forecast.prophet(growth="logistic")(history, future, freq="D")
    for name in ("cap", "floor"):
        limits = {name: 9.0}
        with pytest.raises(ValueError, match='growth="logistic" or rename'):
            forecast.prophet()(
                history.assign(**limits), future.assign(**limits), freq="D"
            )
    with pytest.raises(ValueError, match="string"):
        forecast.prophet()(
            history.rename(columns={"campaign": 3}),
            future.rename(columns={"campaign": 3}),
            freq="D",
        )
    with pytest.raises(ValueError, match="timezone-naive"):
        forecast.prophet()(
            history.assign(ds=history.ds.dt.tz_localize("UTC")),
            future.assign(ds=future.ds.dt.tz_localize("UTC")),
            freq="D",
        )


class _LastWeek:
    """Repeats the last seven targets through the interface of tbats."""

    def __init__(self, **_):
        self.values = None

    def fit(self, values):
        """Keep the last week."""
        self.values = values[-7:]
        return self

    def forecast(self, steps):
        """Continue the week."""
        return np.resize(self.values, steps)


@pytest.mark.parametrize("family", ["BATS", "TBATS"])
def test_inputs_for_other_models(monkeypatch, family):
    """Compare a target-only model with one that uses a known column."""
    provider = types.SimpleNamespace(**{family: _LastWeek})
    monkeypatch.setitem(sys.modules, "tbats", provider)
    monkeypatch.setattr(
        _tbats_search.importlib.util, "find_spec", lambda name: None
    )
    history, _ = _data(known=True)
    history["known_at"] = pd.Timestamp("2024-01-01")
    models = {
        "plain": getattr(forecast, family.lower())([7]),
        "ridge": forecast.model("ridge", lags=(1, 7)),
    }
    fitted = forecast.Predictor(3, known=("campaign",)).fit(
        history, models, windows=2, ensemble_size=1
    )
    assert set(fitted.leaderboard()["model"]) >= set(models)
    rows = forecast.backtest(
        history, models, horizon=3, windows=2, known=("campaign",)
    )
    rows = rows[rows.model == "plain"].reset_index(drop=True)
    alone = forecast.backtest(
        history, {"plain": models["plain"]}, horizon=3, windows=2
    )
    np.testing.assert_array_equal(rows.prediction, alone.prediction)
    lagged = history.set_index(["unique_id", "ds"]).y
    for name, date, value in zip(rows.unique_id, rows.ds, rows.prediction):
        assert value == lagged[name, date - pd.Timedelta(7, "D")]


def _riyadh(length=40, known=False):
    """Give a daily table with local midnights in a zone ahead of UTC."""
    history, _ = _data(length, known=known)
    if known:
        history["known_at"] = pd.Timestamp("2024-01-01")
    return history.assign(ds=history.ds.dt.tz_localize("Asia/Riyadh"))


@pytest.mark.parametrize(
    "call",
    [
        lambda data, model: forecast.predict(data, model, horizon=3),
        lambda data, model: forecast.run(data, model, horizon=3, windows=2),
        lambda data, model: forecast.backtest(
            data, model, horizon=3, windows=2
        ),
        lambda data, model: forecast.Predictor(3).fit(data, model, windows=2),
        lambda data, model: forecast.Predictor(3).fit_single(
            data, *model.values()
        ),
        lambda data, model: forecast.Predictor(3, max_gap=2).fit(
            data[data.ds != data.ds.iat[9]], model, windows=2
        ),
    ],
    ids=["predict", "run", "backtest", "fit", "fit_single", "gaps"],
)
def test_holidays_with_zone(call):
    """Never match holidays with UTC days when the dates were local."""
    data = _riyadh()
    table = pd.DataFrame({"holiday": "closed", "ds": ["2024-03-30"]})
    for model in (
        forecast.prophet(country="SA"),
        forecast.prophet(holidays=table),
    ):
        with pytest.raises(ValueError, match="Asia/Riyadh.*tz_localize"):
            call(data, {"p": model})
    text = data.assign(ds=data.ds.map(lambda date: date.isoformat()))
    with pytest.raises(ValueError, match="UTC.03:00"):
        call(text, {"p": forecast.prophet(country="SA")})


def test_holidays_after_clock_change():
    """London shows UTC in winter only, so the first date is not enough."""
    hours = pd.date_range("2024-03-30", "2024-11-02", freq="h", tz="UTC")
    dates = pd.Series(hours.tz_convert("Europe/London"))
    text = dates.head(72).map(str)
    for ds, zone in ((dates, "London"), (text, "UTC.01:00")):
        data = pd.DataFrame({"ds": ds, "y": 1.0})
        with pytest.raises(ValueError, match=f"{zone}.*event_features"):
            forecast.predict(
                data, {"p": forecast.prophet(country="GB")}, horizon=3, freq="h"
            )


def test_nested_holidays_with_zone():
    """Keep the check behind other recipes and unequal histories."""
    data = _riyadh(known=True)
    paths = forecast.prophet_samples(
        country="SA", num_samples=2, quantiles=[0.1, 0.5, 0.9]
    )
    with pytest.raises(ValueError, match="Asia/Riyadh"):
        forecast.probabilistic(
            data,
            {"p": forecast.adjust_covariates(paths)},
            known=("campaign",),
            horizon=3,
            windows=2,
        )
    data = data.drop(columns=["campaign", "known_at"])
    change = forecast.transform(forecast.prophet(country="SA"), differences=1)
    fitted = forecast.Predictor(3).fit_single(data, change)
    with pytest.raises(ValueError, match="Asia/Riyadh"):
        fitted.predict()
    late = data[(data.unique_id == "A") | (data.ds.dt.month == 4)]
    with pytest.raises(ValueError, match="Asia/Riyadh"):
        forecast.Predictor(3).fit_quantiles(late, {"p": paths}, windows=2)


def test_accepted_dates(monkeypatch):
    """Stop only when a zone moved the clock and holidays depend on it."""
    seen = []

    def fit(frame, target, *_):
        seen.append(frame.ds.iat[0])
        return np.ones(len(frame) - len(target))

    monkeypatch.setattr(classical, "_prophet_fit", fit)
    data = _riyadh()
    local = data.assign(ds=data.ds.dt.tz_localize(None))
    holidays = {"p": forecast.prophet(country="SA")}
    forecast.predict(local, holidays, horizon=3)
    utc = local.assign(ds=local.ds.dt.tz_localize("UTC"))
    forecast.predict(utc, holidays, horizon=3)
    winter = local[local.ds < "2024-03-25"]
    winter = winter.assign(ds=winter.ds.dt.tz_localize("Europe/London"))
    forecast.predict(winter, holidays, horizon=3)
    text = utc.assign(ds=utc.ds.map(lambda date: date.isoformat()))
    forecast.predict(text, holidays, horizon=3)
    assert set(seen) == {pd.Timestamp("2024-03-01")}
    forecast.predict(data, {"p": forecast.prophet()}, horizon=3)
    assert seen[-1] == pd.Timestamp("2024-02-29 21:00")


@pytest.mark.parametrize("provider", ["prophet", "tbats"])
def test_install_hint(monkeypatch, provider):
    """Give a precise installation hint only for an absent provider."""
    monkeypatch.setitem(sys.modules, provider, None)
    with pytest.raises(ImportError, match=rf"falak-ml\[{provider}\]"):
        getattr(forecast, provider)()(*_data(), freq="D")


def test_transitive_import_error(monkeypatch):
    """Preserve a provider's internal import errors for diagnostics."""

    def fail(name):
        assert name == "prophet"
        raise ModuleNotFoundError("internal", name="other")

    monkeypatch.setattr(classical.importlib, "import_module", fail)
    with pytest.raises(ModuleNotFoundError, match="internal"):
        forecast.prophet()(*_data(), freq="D")


def test_invalid_result(monkeypatch):
    """Never return incomplete or nonfinite provider predictions."""
    monkeypatch.setattr(classical, "_prophet_fit", lambda *_: [1, 2, np.nan])
    with pytest.raises(ValueError, match="finite prediction"):
        forecast.prophet()(*_data(), freq="D")
