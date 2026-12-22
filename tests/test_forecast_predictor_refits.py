# SPDX-License-Identifier: SUL-1.0
"""Compare managed validation against explicit schedules with delayed labels."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

dummy = pytest.importorskip("sklearn.dummy")

# The last two values arrive early, so the final fit has a single example.
pytestmark = pytest.mark.filterwarnings("ignore:A model learns from fewer")


def _history():
    frame = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=40),
            "y": np.arange(40, dtype=float),
        }
    )
    frame["available_at"] = frame.ds + pd.Timedelta(36, "h")
    frame.loc[38:, "available_at"] = frame.ds[38:]
    return frame


def _mean(estimator=dummy.DummyRegressor):
    return forecast.regression(
        estimator(),
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


def _validate(data, **options):
    return forecast.Predictor(1).fit(
        data,
        {"mean": _mean()},
        cutoffs=data.ds[32:36].tolist(),
        **options,
    )


@pytest.mark.parametrize(
    "options,training_end",
    [
        ({}, [30, 31, 32, 33]),
        ({"validation_refit": 2}, [30, 30, 32, 32]),
        ({"validation_refit": False}, [30, 30, 30, 30]),
    ],
)
def test_released_labels_and_explicit_refits(options, training_end):
    data = _history()
    # This value is only available from the third issue onward.
    data.loc[32, "y"] = 10000
    fitted = _validate(data, **options)
    rows = fitted.validation_predictions().query("model == 'mean'")
    # The lag-1 training design drops the initial context target.
    expected = [data.y.loc[1:end].mean() for end in training_end]
    np.testing.assert_allclose(rows.prediction, expected)
    np.testing.assert_allclose(rows.reference, data.y.loc[30:33])
    np.testing.assert_allclose(rows.actual, data.y.loc[32:35])
    np.testing.assert_allclose(fitted.predict().prediction, 39.0)


def test_shifted_delay_cannot_silently_reuse_an_incompatible_model():
    data = _history()
    data.loc[31, "available_at"] = data.ds[34]
    with pytest.raises(ValueError, match="Release delays"):
        _validate(data, validation_refit=2)
    rows = _validate(data).validation_predictions().query("model == 'mean'")
    assert rows.bridge.tolist() == [1, 2, 3, 1]


class _FailsAfterFirstWindow(dummy.DummyRegressor):
    def fit(self, x, y, sample_weight=None):
        if len(y) == 32:
            raise ValueError("Second scheduled fit failed")
        return super().fit(x, y, sample_weight=sample_weight)


def test_failed_refit_drops_entire_candidate_or_preserves_previous_state():
    data = _history()
    predictor = _validate(data)
    before = predictor.predict()
    settings = dict(
        models={"broken": _mean(_FailsAfterFirstWindow), "ok": _mean()},
        cutoffs=data.ds[32:36].tolist(),
        validation_refit=2,
    )
    with pytest.raises(ValueError, match="Second scheduled fit"):
        predictor.fit(data, **settings)
    pd.testing.assert_frame_equal(predictor.predict(), before)
    predictor.fit(data, **settings, on_error="skip")
    assert predictor.model_names == ("ok", "ensemble")
    assert predictor.failed_models().model.tolist() == ["broken"]
    rows = predictor.validation_predictions()
    assert set(rows.model) == {"ok", "ensemble"}
    np.testing.assert_allclose(
        rows[rows.model == "ok"].prediction, [15.5, 15.5, 16.5, 16.5]
    )
