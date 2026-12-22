# SPDX-License-Identifier: SUL-1.0
"""Exercises forecast adjustments in original units and feature space."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast


def _fitted(strategy="recursive"):
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 10),
            "ds": list(pd.date_range("2020-01-01", periods=10)) * 2,
            "y": np.r_[np.arange(10), 100 + np.arange(10) * 5],
        }
    )
    model = forecast.regression(
        linear_model.LinearRegression(),
        strategy=strategy,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
    )
    return forecast.fit_regression(
        data, model, horizon=3 if strategy == "recursive" else [1, 3]
    )


def test_recursive_feedback_is_in_original_units():
    fit = _fitted()
    baseline = fit.predict()
    inputs = []
    outputs = []

    def before(frame):
        inputs.append(frame.copy())
        if len(inputs) == 2:
            frame.loc[:, "lag1"] = 0.0
        return frame

    def after(series):
        outputs.append(series.copy())
        if len(outputs) == 1:
            series.iloc[:] = [20, 200]
        return series

    actual = fit.predict(before_predict=before, after_predict=after)
    assert len(inputs) == len(outputs) == 3
    assert tuple(inputs[0].columns) == fit.feature_names
    for index, values in enumerate(outputs):
        assert values.index.names == ["unique_id", "ds", "horizon"]
        assert values.index.equals(inputs[index].index)
        assert (
            values.index.get_level_values("horizon").tolist() == [index + 1] * 2
        )
    np.testing.assert_allclose(outputs[0], [10, 150])
    np.testing.assert_allclose(
        inputs[1].lag1,
        [15.5 / np.std(np.arange(10)), 77.5 / np.std(np.arange(10) * 5)],
    )
    np.testing.assert_allclose(
        actual.prediction, [20, 5.5, 6.5, 200, 127.5, 132.5]
    )
    pd.testing.assert_frame_equal(fit.predict(), baseline)


@pytest.mark.parametrize("strategy", ["stacked", "direct"])
def test_selected_leads_and_subset(strategy):
    fit = _fitted(strategy).subset(["b"])
    seen = []

    def replace(series):
        seen.append(series.index)
        return pd.Series(
            series.index.get_level_values("horizon") * 10, index=series.index
        )

    actual = fit.predict(after_predict=replace)
    assert len(seen) == (1 if strategy == "stacked" else 2)
    assert list(actual.prediction) == [10, 30]
    assert list(actual.horizon) == [1, 3]
    np.testing.assert_allclose(
        fit.predict(before_predict=lambda frame: frame).prediction,
        fit.predict().prediction,
    )


@pytest.mark.parametrize("hook", ["before_predict", "after_predict"])
@pytest.mark.parametrize(
    "bad",
    [
        lambda obj: obj.iloc[::-1],
        lambda obj: obj * float("nan"),
        lambda obj: obj.to_numpy(),
    ],
)
def test_invalid_hook_values_are_rejected(hook, bad):
    fit = _fitted()
    with pytest.raises(ValueError, match=hook):
        fit.predict(**{hook: bad})
    with pytest.raises(TypeError, match=hook):
        fit.predict(**{hook: True})


def test_renamed_columns_are_rejected():
    fit = _fitted()
    with pytest.raises(ValueError, match="before_predict"):
        fit.predict(
            before_predict=lambda frame: frame.rename(columns={"lag1": "x"})
        )
