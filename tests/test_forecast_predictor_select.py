# SPDX-License-Identifier: SUL-1.0
"""Selective evaluation must skip unused members without changing votes."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _predictor_fit

pytest.importorskip("sklearn")


def _series(name="a", start="2023-01-01"):
    time = np.arange(60)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range(start, periods=len(time)),
            "y": time / 4 + np.sin(time / 3 + (name == "b")),
        }
    )


@pytest.fixture(scope="module", name="predictor")
def _fitted():
    return forecast.Predictor(3, metric="mae").fit(
        _series(),
        models={
            "ridge": forecast.regression(),
            "recent": forecast.model("naive"),
        },
        windows=2,
        ensemble_size=1,
    )


def test_shared_votes_run_once(predictor, monkeypatch):
    data = _series(start=predictor.origin).head(3)
    expected = predictor.evaluate(data)
    weights = predictor.weights
    voted = next(name for name, weight in weights.items() if weight)
    calls = []
    predict = _predictor_fit.Fit.predict

    def record(self, source, model):
        calls.append(model)
        return predict(self, source, model)

    monkeypatch.setattr(_predictor_fit.Fit, "predict", record)
    selected = ["ensemble", voted]
    result = predictor.evaluate(data, models=selected)
    assert calls == [voted]
    assert predictor.weights == weights
    pd.testing.assert_frame_equal(
        result, expected.set_index("model").loc[selected].reset_index()
    )
    calls.clear()
    rows = predictor.panel_predictions(
        _series("b", "2024-01-01"), models="ensemble", windows=2
    )
    assert list(rows.model.unique()) == ["ensemble"]
    assert calls == [voted, voted]


def test_mixed_panel(predictor):
    data = pd.concat(
        [_series(name, "2024-01-01") for name in ("a", "c")], ignore_index=True
    )
    full = predictor.panel_predictions(data, windows=3, step=1)
    rows = predictor.panel_predictions(data, windows=3, step=1, models="ridge")
    pd.testing.assert_frame_equal(
        rows, full[full.model == "ridge"].reset_index(drop=True)
    )
    scores = predictor.evaluate_panel(data, windows=3, step=1, models="ridge")
    assert list(scores.model) == ["ridge"]
    assert scores.mae.item() == pytest.approx(
        np.mean(np.abs(rows.prediction - rows.actual))
    )


def test_unused_joint_member_does_not_block_one_series():
    train = pd.concat([_series("a"), _series("b")], ignore_index=True)
    model = forecast.Predictor(2, metric="mae").fit(
        train,
        models={"joint": forecast.varima(), "recent": forecast.model("naive")},
        windows=1,
    )
    later = _series("a", "2024-01-01")
    with pytest.raises(ValueError, match="all series"):
        model.evaluate_panel(later)
    scores = model.evaluate_panel(later, models="recent")
    assert list(scores.model) == ["recent"]
    with pytest.raises(ValueError, match="all series"):
        model.evaluate_panel(later, models="joint")


@pytest.mark.parametrize(
    "models", ["bad", [], [1], ["ridge", "ridge"], {"ridge"}]
)
def test_invalid_names(predictor, models):
    with pytest.raises(ValueError, match="model"):
        predictor.evaluate_panel(_series("c"), models=models)
