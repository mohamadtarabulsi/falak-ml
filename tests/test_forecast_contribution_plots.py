# SPDX-License-Identifier: SUL-1.0
"""Check plotted effects against model outputs and independent sums."""

import io

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.contribution_plots import plot_contributions

pytest.importorskip("matplotlib")


@pytest.fixture(name="rows", scope="module")
def _effects():
    """Explain recursive forecasts with two distinct targets."""
    days = np.arange(40)
    history = pd.DataFrame(
        {
            "unique_id": "north",
            "ds": pd.date_range("2026-01-01", periods=len(days)),
            "y": days + np.sin(days),
        }
    )
    south = history.assign(unique_id="south", y=300 - history.y)
    data = pd.concat([history, south], ignore_index=True)
    design = forecast.preprocess_regression(data)
    return forecast.shap_values(design.fit(), design, horizon=3)


def _bars(figure):
    image = io.BytesIO()
    figure.savefig(image, format="png")
    assert image.tell() > 1000
    axis = figure.axes[0]
    return {
        label.get_text(): rect.get_width()
        for label, rect in zip(axis.get_yticklabels(), axis.patches)
    }


def test_local_values(rows):
    """Even the truncated chart reconciles signed effects to the forecast."""
    selected = rows[(rows.unique_id == "north") & (rows.horizon == 2)]
    figure = plot_contributions(
        rows,
        model="Ridge",
        unique_id="north",
        origin="2026-02-09T19:00:00-05:00",
        horizon=2,
        top=1,
    )
    bars = _bars(figure)
    assert len(bars) == 2
    largest = selected.loc[selected.contribution.abs().idxmax()]
    assert bars[largest.feature] == largest.contribution
    assert largest.base_value + sum(bars.values()) == pytest.approx(
        largest.prediction
    )
    title = figure.axes[0].get_title(loc="left")
    for expected in ("Ridge", "north", "2026-02-11", "lead 2", "2026-02-10"):
        assert expected in title


def test_aggregate(rows):
    """Opposite signs do not cancel over leads or IDs."""
    bars = _bars(plot_contributions(rows, aggregate=True, top=100))
    expected = rows.contribution.abs().groupby(rows.feature).mean()
    assert bars == pytest.approx(expected.to_dict())


def test_grouped_refits():
    """Use named groups and baselines from a refitting explanation."""

    def mean(history, future, *, freq):
        assert freq == "D"
        return future.assign(prediction=history.y.iloc[-2:].mean())

    data = pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=3), "y": [10, 12, 4]}
    )
    result = forecast.shapley(
        data,
        {"recent": mean, "other": mean},
        horizon=1,
        lag_groups={"close": [1], "open": [2]},
    )
    with pytest.raises(ValueError, match="one model"):
        plot_contributions(result)
    bars = _bars(plot_contributions(result, model="recent"))
    assert bars == pytest.approx(
        {"close": -3.0, "open": 1.0, "Additivity error": 0}
    )


def test_neural():
    """Each neural feature keeps its role and unexplained residual."""
    pytest.importorskip("torch")
    data = pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=10), "y": np.arange(10)}
    )
    fitted = forecast.neural(
        "gru", context=2, block_size=1, calendar=False, epochs=1
    ).fit(data)
    rows = forecast.neural_shap_values(fitted, data, horizon=2)
    bars = _bars(plot_contributions(rows, horizon=1))
    assert any(" / " in label for label in bars)
    assert bars["Additivity error"] == rows.additivity_error.iloc[0]
    assert sum(bars.values()) + rows.base_value.iloc[0] == pytest.approx(
        rows.prediction.iloc[0]
    )
    summary = _bars(plot_contributions(rows, aggregate=True))
    assert summary["Additivity error"] == pytest.approx(
        rows.additivity_error.abs().mean()
    )


def test_require_complete_explanations(rows):
    """Fail on missing features, conflicting predictions or invalid amounts."""
    with pytest.raises(TypeError, match="Shapley"):
        plot_contributions("not a table")
    with pytest.raises(ValueError, match="complete"):
        plot_contributions(rows.drop(columns="contribution"))
    with pytest.raises(ValueError, match="finite"):
        plot_contributions(rows.assign(base_value=np.inf))
    with pytest.raises(ValueError, match="Duplicate"):
        plot_contributions(pd.concat([rows, rows.head(1)]))
    with pytest.raises(ValueError, match="same set"):
        plot_contributions(rows.iloc[1:], aggregate=True)
    broken = rows.copy()
    broken.loc[0, "prediction"] += 1
    with pytest.raises(ValueError, match="Inconsistent"):
        plot_contributions(broken)
    with pytest.raises(ValueError, match="reproduce"):
        plot_contributions(rows.assign(prediction=rows.prediction + 1))


def test_select_one_forecast(rows):
    with pytest.raises(ValueError, match="one forecast"):
        plot_contributions(rows)
    with pytest.raises(ValueError, match="No forecast"):
        plot_contributions(rows, horizon=9)
    with pytest.raises(TypeError, match="aggregate"):
        plot_contributions(rows, aggregate=1)
