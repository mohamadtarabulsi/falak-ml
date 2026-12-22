# SPDX-License-Identifier: SUL-1.0
"""Test forecast inversion over held-out periods, gaps and sample paths."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _panel(size=70):
    """Return two series with a common calendar and different slopes."""
    t = np.arange(size)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], size),
            "ds": np.tile(pd.date_range("2024-01-01", periods=size), 2),
            "y": np.concatenate((t, 500.0 - 2.0 * t)),
        }
    )


@pytest.mark.parametrize("scale", [False, True, "standard", "minmax", "robust"])
@pytest.mark.parametrize("log", [False, True])
def test_scale(scale, log):
    """Location, scale and log are per-series and rounded only once."""
    data = _panel()
    saved = data.copy()
    model = forecast.transform(forecast.model("naive"), scale=scale, log1p=log)
    rows = forecast.predict(data, {"last": model}, horizon=4)
    np.testing.assert_allclose(rows["prediction"], rows["reference"])
    pd.testing.assert_frame_equal(data, saved)


@pytest.mark.parametrize("lags", [1, (1, 7), (7, 1), "auto"])
def test_recursive_inversion(lags):
    """Recover trend plus seasonality through a publication delay."""
    data = _panel()
    if lags != 1:
        data["y"] += data.ds.dt.dayofweek * 10
    data["available_at"] = data["ds"] + pd.Timedelta(1, unit="D")
    model = forecast.transform(
        forecast.model("naive"),
        differences=lags,
        season_length=7 if lags == "auto" else None,
        scale="robust",
    )
    rows = forecast.backtest(data, {"trend": model}, horizon=17, windows=2)
    assert (rows["bridge"] == 1).all()
    np.testing.assert_allclose(rows["prediction"], rows["actual"])


def test_fit_per_origin():
    """An outlier in the test period cannot change earlier scale parameters."""
    data = _panel()
    data.loc[data.ds == data.ds.max(), "y"] = 999999

    def center(history, future, *, freq):
        assert freq == "D"
        for _, frame in history.groupby("unique_id"):
            assert frame["y"].mean() == pytest.approx(0)
            assert frame["y"].std(ddof=0) == pytest.approx(1)
        return future.assign(prediction=0.0)

    model = forecast.transform(center, scale=True)
    rows = forecast.backtest(data, {"mean": model}, horizon=1, windows=2)
    for name, row in rows.groupby("unique_id"):
        expected = [33.5, 34.0] if name == "a" else [433, 432]
        np.testing.assert_allclose(row.sort_values("ds").prediction, expected)


def test_auto():
    """Different differencing orders share the shorter calendar."""
    data = _panel()
    data.loc[data.unique_id == "b", "y"] = 9

    def check(history, future, *, freq):
        assert freq == "D"
        assert len(history) == 2 * 69
        assert history["y"].unique().tolist() == [1.0, 9.0]
        return forecast.model("naive")(history, future, freq=freq)

    model = forecast.transform(check, differences="auto", season_length=90)
    rows = forecast.predict(data, {"last": model}, horizon=2)
    np.testing.assert_allclose(rows["prediction"], [70, 71, 9, 9])


def test_sample_paths():
    """Each reordered path recovers its own levels independently."""

    def paths(history, future, *, freq):
        assert freq == "D"
        assert len(history) == 138
        return pd.concat(
            [
                future.assign(prediction=step, sample=i)
                for i, step in enumerate([1.0, -3.0])
            ],
            ignore_index=True,
        ).iloc[::-1]

    model = forecast.transform(paths, differences=1)
    rows = forecast.probabilistic(_panel(), {"paths": model}, horizon=4)
    step = np.where(rows["sample"] == 0, 1.0, -3.0)
    expected = rows.reference + rows.horizon * step
    np.testing.assert_allclose(rows.prediction, expected)


def test_quantiles():
    """Invert monotone transforms and reject accumulating marginal quantiles."""
    data = _panel()
    data["y"] = 2.0
    recipe = forecast.npts_samples(num_samples=5, quantiles=(0.2, 0.8))
    model = forecast.transform(recipe, scale=True, log1p=True)
    rows = forecast.probabilistic(data, {"q": model}, horizon=2)
    np.testing.assert_allclose(rows.prediction, 2.0)
    with pytest.raises(ValueError, match="sample paths"):
        forecast.probabilistic(
            data, {"q": forecast.transform(recipe, differences=1)}, horizon=2
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": 1},
        {"scale": "custom"},
        {"differences": "weekly"},
        {"differences": True},
        {"differences": [1, 0]},
        {"season_length": 7},
        {"log1p": 1},
    ],
)
def test_configuration(kwargs):
    """Invalid settings fail at construction time."""
    with pytest.raises(ValueError):
        forecast.transform(forecast.model("naive"), **kwargs)


@pytest.mark.parametrize(
    "kwargs, message",
    [({"log1p": True}, "above -1"), ({"differences": 70}, "history")],
)
def test_insufficient_history(kwargs, message):
    """Report incompatible targets and too few observations."""
    with pytest.raises(ValueError, match=message):
        forecast.predict(
            _panel().assign(y=-1),
            {"last": forecast.transform(forecast.model("naive"), **kwargs)},
            horizon=1,
        )


@pytest.mark.parametrize("bad", [None, "hello", np.inf, True, 2**53 + 1, 1e5])
def test_output_validation(bad):
    """Fail before returning corrupt forecasts in original units."""

    def model(history, future, *, freq):
        assert len(history) and freq == "D"
        if bad is None:
            return future.loc[future.unique_id == "a"].assign(prediction=0)
        return future.assign(prediction=bad)

    with pytest.raises(ValueError):
        forecast.predict(
            _panel(),
            {"invalid": forecast.transform(model, log1p=True)},
            horizon=2,
        )
