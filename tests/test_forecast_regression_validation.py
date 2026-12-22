# SPDX-License-Identifier: SUL-1.0
"""Exercises the panel regression input and output contracts."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import linear_model

from falak_ml.forecast import _ridge_frozen
from falak_ml.forecast import _ridge_windows
from falak_ml.forecast import direction
from falak_ml.forecast.regression import regression


class _BrokenRegressor(base.RegressorMixin, base.BaseEstimator):
    """Emits controlled invalid outputs for checking the forecast boundary."""

    def __init__(self, result):
        self.result = result

    def fit(self, design, targets):
        assert len(design) == len(targets)
        return self

    def predict(self, design):
        assert design.ndim == 2
        return np.asarray(self.result)


@pytest.fixture(name="panel")
def _panel():
    dates = pd.date_range("2024-04-01", periods=20)
    return (
        pd.DataFrame({"unique_id": "a", "ds": dates[:16], "y": np.arange(16)}),
        pd.DataFrame({"unique_id": "a", "ds": dates[16:]}),
    )


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"strategy": "unknown"}, "strategy"),
        ({"estimator": linear_model.LogisticRegression()}, "regressor"),
        ({"estimator": linear_model.Ridge}, "regressor"),
        ({"lags": (), "windows": (), "ewm": ()}, "at least one"),
        ({"lags": (0,)}, "positive integers"),
        ({"lags": (np.timedelta64(1, "D"),)}, "positive integers"),
        ({"ewm": (np.timedelta64(1, "D"),)}, "alpha"),
        ({"lags": (True,)}, "positive integers"),
        ({"windows": (-1,)}, "positive integers"),
        ({"windows": (1.5,)}, "positive integers"),
        ({"transforms": {0: np.mean}}, "positive integers"),
        ({"ewm": (True,)}, "alpha"),
        ({"ewm": ("0.5",)}, "alpha"),
        ({"ewm": (np.nan,)}, "alpha"),
        ({"ewm": (0,)}, "alpha"),
        ({"ewm": (1.1,)}, "alpha"),
    ],
)
def test_invalid_estimator_and_feature_options(options, expected):
    with pytest.raises(ValueError, match=expected):
        regression(**options)


@pytest.mark.parametrize(
    "options",
    [
        {"scale": 1},
        {"calendar": "yes"},
        {"transforms": []},
        {"transforms": {2: 7}},
    ],
)
def test_invalid_option_types(options):
    with pytest.raises(TypeError):
        regression(**options)


@pytest.mark.parametrize(
    "result", [np.nan, np.zeros((1, 1)), [np.inf], [2j], ["string"]]
)
def test_invalid_estimators_and_transforms_fail_closed(panel, result):
    history, future = panel
    models = [
        regression(_BrokenRegressor(result)),
        regression(transforms={2: lambda _: result}),
    ]
    for model in models:
        with pytest.raises(ValueError, match="finite value per ID"):
            model(history, future, freq="D")


def test_infinite_rescaled_prediction(panel):
    history, future = panel
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="Rescaled predictions"):
            regression(_BrokenRegressor([1e308]), strategy="direct")(
                history, future, freq="D"
            )


@pytest.mark.parametrize(
    "strategy, minimum", [("recursive", 8), ("direct", 11)]
)
def test_minimum_sample_count_includes_lookback_and_lead(
    panel, strategy, minimum
):
    history, future = panel
    forecast = regression(strategy=strategy)
    with pytest.raises(ValueError, match=f"at least {minimum}"):
        forecast(history.tail(minimum - 1), future, freq="D")
    result = forecast(history.tail(minimum), future, freq="D")
    assert len(result) == len(future)


def test_malformed_panels_rejected_before_fit(panel):
    history, future = panel
    for past, grid, expected in [
        (history, future.iloc[:0], "nonempty"),
        (history.drop(columns="ds"), future, "nonempty"),
        (history.assign(ds="2024-01-01"), future, "nonempty"),
        (history.assign(unique_id=None), future, "nonempty"),
        (history, future.assign(y=0), "Only history"),
        (history.assign(weather=1), future, "Covariates"),
        (history.drop(columns="y"), future, "Only history"),
        (history, future.assign(unique_id="other"), "regular"),
        (history.drop(index=5), future, "regular"),
        (history, future.iloc[1:], "regular"),
        (history, future.iloc[[0, 0]], "regular"),
        (history.assign(y=np.nan), future, "finite"),
        (history.assign(y=2j), future, "real numbers"),
        (history.assign(x=1), future.assign(x=np.inf), "finite"),
        (history.assign(x=1), future.assign(x="bad"), "real numbers"),
    ]:
        with pytest.raises(ValueError, match=expected):
            regression()(past, grid, freq="D")


@pytest.mark.parametrize(
    "options",
    [
        {"ewm": (1.0,)},
        {"lags": (np.uint64(1),)},
        {"windows": (3,)},
    ],
)
def test_each_family_can_be_used_alone(panel, options):
    history, future = panel
    spec = {"lags": (), "windows": (), "ewm": (), "calendar": False}
    model = regression(**(spec | options))
    result = model(history, future, freq="D")
    assert np.isfinite(result.prediction).all()


@pytest.mark.parametrize("freq", [None, " ", "-1D", "0D"])
def test_invalid_frequency(panel, freq):
    history, future = panel
    with pytest.raises(ValueError, match="positive frequency"):
        regression()(history, future, freq=freq)


def _stores():
    """Two stores with different starts and one shared end."""
    dates = pd.date_range("2026-01-01", periods=30)
    return pd.concat(
        [
            pd.DataFrame({"unique_id": "b", "ds": dates, "y": np.arange(30.0)}),
            pd.DataFrame({"unique_id": "a", "ds": dates[9:], "y": 1.0}),
        ],
        ignore_index=True,
    )


def test_different_ends_across_workers_are_named():
    """Reports both dates and the option for series that end earlier."""
    frame = _stores()
    recipe = _ridge_frozen.recipe(None, 1, {})
    request = _ridge_windows.Request(recipe, 0, None, None)
    plans = [
        _ridge_windows.scan(part, request, check_ids=False)
        for part in (frame[:30], frame[30:-1])
    ]
    message = _ridge_windows.merge(*plans)
    assert "2026-01-29 00:00:00 and some at 2026-01-30 00:00:00" in message
    assert "per_series=True" in message


@pytest.mark.parametrize("build", [regression, direction.direction_model])
def test_messages_show_how_to_write_lags(build) -> None:
    with pytest.raises(TypeError) as caught:
        build(lags=12)
    assert str(caught.value) == (
        "lags must be a sequence of positive integers. Pass [12] for 12 "
        "alone, or range(1, 13) for 1 to 12."
    )
    assert build(lags=range(1, 13)).spec.lags == tuple(range(1, 13))
    with pytest.raises(TypeError, match="^windows must be .* Pass .7. for 7 "):
        build(windows=7)
    with pytest.raises(TypeError, match="^lags .* positive integers.$"):
        build(lags=0)
    with pytest.raises(ValueError, match="back in time: pass 12, not -12.$"):
        build(lags=[-12, -1])
    with pytest.raises(ValueError, match="must be positive integers.$"):
        build(lags=[1, 0])
    with pytest.raises(TypeError, match="not iterable"):
        build(windows=True)
