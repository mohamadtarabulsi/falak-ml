# SPDX-License-Identifier: SUL-1.0
"""Check invertible local and global target preprocessing."""

import numpy as np
import pandas as pd
import pytest
from sklearn import preprocessing

from falak_ml import forecast


def _panel():
    """Returns a positive panel with two very different series."""
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 40),
            "ds": np.tile(pd.date_range("2020", periods=40), 2),
            "y": np.r_[np.exp(np.linspace(-2, 2, 40)), np.full(40, 11.0)],
        }
    )


def test_boxcox():
    """A symmetric log grid selects a near-zero local exponent."""

    def check(history, future, *, freq):
        assert freq == "D"
        np.testing.assert_allclose(
            history.y.iloc[:40], np.linspace(-2, 2, 40), atol=1e-5
        )
        np.testing.assert_allclose(history.y.iloc[40:], 0)
        return forecast.model("naive")(history, future, freq=freq)

    model = forecast.transform(check, boxcox=True)
    result = forecast.predict(_panel(), {"m": model}, horizon=5)
    np.testing.assert_allclose(result.prediction, result.reference)


def test_fold_global_transform():
    """Refit one scaler on the released panel, with no state on the template."""
    scaler = preprocessing.StandardScaler(copy=False)

    def mean(history, future, *, freq):
        assert freq == "D"
        assert history.y.mean() == pytest.approx(0)
        assert history.y.std(ddof=0) == pytest.approx(1)
        assert history.y.iloc[:35].mean() < 0
        return future.assign(prediction=0.0)

    model = forecast.transform(mean, global_transformer=scaler)
    data = _panel()
    data.loc[data.ds.eq(data.ds.max()), "y"] = 1234567.0
    saved = data.copy()
    result = forecast.backtest(data, {"m": model}, horizon=2, windows=3)
    for origin, frame in result.groupby("origin"):
        np.testing.assert_allclose(
            frame.prediction, data.loc[data.ds < origin, "y"].mean()
        )
    pd.testing.assert_frame_equal(data, saved)
    assert not hasattr(scaler, "mean_")


def test_global_differencing():
    """Undo first differences before applying the inverse column transform."""
    data = _panel()
    data["y"] = np.arange(len(data))
    model = forecast.transform(
        forecast.model("naive"),
        global_transformer=preprocessing.RobustScaler(),
        differences=1,
        scale=True,
    )
    result = forecast.backtest(data, {"trend": model}, horizon=3, windows=2)
    np.testing.assert_allclose(result.prediction, result.actual)


@pytest.mark.parametrize(
    "settings",
    [
        {"log1p": True, "boxcox": True},
        {"boxcox": 1},
        {"global_transformer": preprocessing.StandardScaler(), "boxcox": True},
        {"global_transformer": object()},
    ],
)
def test_bad_transforms(settings):
    """Reject incompatible transforms before the first fit."""
    with pytest.raises(ValueError):
        forecast.transform(forecast.model("naive"), **settings)


def test_bad_values():
    """Reject both invalid inputs and undefined inverses."""

    def invalid(history, future, *, freq):
        assert len(history) and freq == "D"
        return future.assign(prediction=-10.0)

    model = forecast.transform(invalid, boxcox=True)
    with pytest.raises(ValueError, match="positive"):
        forecast.predict(_panel().assign(y=0.0), {"m": model}, horizon=1)
    with pytest.raises(ValueError, match="inverse domain"):
        forecast.predict(_panel(), {"m": model}, horizon=1)
    model = forecast.transform(
        invalid,
        global_transformer=preprocessing.FunctionTransformer(
            lambda x: x.ravel(), check_inverse=False
        ),
    )
    with pytest.raises(ValueError, match="shape"):
        forecast.predict(_panel(), {"m": model}, horizon=1)
