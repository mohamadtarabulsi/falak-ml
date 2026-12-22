# SPDX-License-Identifier: SUL-1.0
"""Name the model and the window in which a model failed."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml import forecast


class _Breaks(base.RegressorMixin, base.BaseEstimator):
    """Predicts the mean, but can't be trained on some numbers of rows."""

    def __init__(self, n_rows=()):
        self.n_rows = n_rows

    def fit(self, design, targets):
        """Raises an error for the chosen numbers of rows."""
        if len(targets) in self.n_rows:
            raise KeyError("store_7")
        self.n_features_in_ = design.shape[1]
        self.level_ = float(np.mean(targets))
        return self

    def predict(self, design):
        """Returns the mean for every row."""
        return np.full(len(design), self.level_)


def _data(n=30, name="a"):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2025-01-01", periods=n),
            "y": 9 + np.sin(np.arange(n)),
        }
    )


def _regression(*n_rows):
    return forecast.regression(_Breaks(n_rows), lags=(1,), windows=())


def _broken(history, future, **_):
    raise KeyError(f"{len(history)} and {len(future)} rows")


# Two windows of 2 days start on days 27 and 29 of January. Each trains on
# one row less than its history because of the first lag.
@pytest.mark.parametrize(
    ("model", "place"),
    [
        (_regression(25), "window starting 2025-01-27 00:00:00"),
        (_regression(27), "window starting 2025-01-29 00:00:00"),
        (_regression(29), "final fit"),
        (_broken, "window starting 2025-01-27 00:00:00"),
    ],
)
def test_an_error_names_the_model_and_the_window(model, place):
    lineup = {"naive": forecast.model("naive"), "mine": model}
    with pytest.raises(KeyError) as caught:
        forecast.Predictor(2).fit(_data(), lineup, windows=2)
    assert caught.value.__notes__ == [f"Model 'mine', {place}"]


def test_an_error_in_a_calibration_window_names_it():
    with pytest.raises(KeyError) as caught:
        forecast.Predictor(2).fit_single(
            _data(), _regression(25), name="mine", calibration_windows=2
        )
    (note,) = caught.value.__notes__
    assert note == "Model 'mine', window starting 2025-01-27 00:00:00"


def test_an_error_with_series_that_end_apart_names_the_window():
    data = pd.concat([_data(30, "a"), _data(26, "b")], ignore_index=True)
    model = forecast.StaggeredPredictor(forecast.Predictor(2))
    with pytest.raises(KeyError) as caught:
        model.fit(data, {"mine": _broken}, windows=1)
    (note,) = caught.value.__notes__
    assert note.startswith("Model 'mine', window starting 2025-01-")


def test_errors_and_failed_models_use_integer_steps():
    def twice(_, future, **__):
        rows = future[["unique_id", "ds"]].assign(prediction=1.0)
        rows["ds"] = rows["ds"].min()
        return rows

    data = _data().assign(ds=range(101, 131))
    naive = forecast.model("naive")
    for model, error in ((_broken, KeyError), (twice, ValueError)):
        with pytest.raises(error) as caught:
            forecast.Predictor(2, freq=1).fit(
                data, {"mine": model, "naive": naive}, windows=1
            )
        assert caught.value.__notes__ == ["Model 'mine', window starting 129"]
    result = forecast.Predictor(2, freq=1).fit(
        data, {"mine": twice, "naive": naive}, windows=1, on_error="skip"
    )
    message = result.failed_models()["message"].item()
    assert message.endswith("two rows for 'a' at 129")


def test_a_model_with_its_own_comparison_keeps_its_name_and_window():
    def nested(history, future, **_):
        inner = forecast.Predictor(2).fit(
            history[["unique_id", "ds", "y"]],
            {"inner": forecast.model("naive")},
            windows=1,
        )
        if len(history) == 28:
            raise KeyError("store_7")
        rows = inner.predict()[["unique_id", "ds", "prediction"]]
        return future[["unique_id", "ds"]].merge(rows)

    with pytest.raises(KeyError) as caught:
        forecast.Predictor(2).fit(_data(), {"mine": nested}, windows=2)
    (note,) = caught.value.__notes__
    assert note == "Model 'mine', window starting 2025-01-29 00:00:00"


def test_an_error_of_the_metric_names_no_model():
    def metric(rows):
        raise KeyError(f"{len(rows)} rows")

    with pytest.raises(KeyError) as caught:
        forecast.Predictor(2, metric=metric).fit(
            _data(), {"mine": _regression()}, windows=2
        )
    assert not hasattr(caught.value, "__notes__")


def test_an_error_outside_a_comparison_carries_no_note():
    with pytest.raises(KeyError) as caught:
        forecast.backtest_staggered(_data(), _regression(28), windows=1)
    assert not hasattr(caught.value, "__notes__")
