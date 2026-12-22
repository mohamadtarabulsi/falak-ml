# SPDX-License-Identifier: SUL-1.0
"""Independent rolling evaluations of fitted, immutable predictor recipes."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")


def _series(name="a", start="2023-01-01"):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range(start, periods=60),
            "y": np.sin(np.arange(60) / 10),
        }
    )


def _panel(start="2023-01-01"):
    return pd.concat(
        [_series("a", start), _series("b", start)], ignore_index=True
    )


def _fit():
    return forecast.Predictor(3, metric="mae").fit(
        _panel(),
        models={
            "ridge": forecast.regression(),
            "recent": forecast.model("naive"),
        },
        windows=2,
    )


def test_transfer_windows(tmp_path):
    """Matches a manual transfer with successive context updates."""
    model = _fit()
    original = model.predict()
    path = tmp_path / "panel.falak"
    model.save(path)
    loaded = forecast.Predictor.load(path)
    fresh = _series("new", "2023-02-01")
    actual = model.panel_predictions(fresh.iloc[::-1], windows=3, step=1)
    pd.testing.assert_frame_equal(
        actual, loaded.panel_predictions(fresh, windows=3, step=1)
    )
    assert len(actual) == 27
    manual = model.transfer(fresh.iloc[:-5])
    for index in range(3):
        if index:
            manual.update(fresh.iloc[[54 + index]])
        expected = manual.predict()
        observed = actual[actual.model == "ensemble"].iloc[
            index * 3 : index * 3 + 3
        ]
        np.testing.assert_allclose(expected.prediction, observed.prediction)
        np.testing.assert_allclose(
            observed.actual, fresh.y.iloc[55 + index : 58 + index]
        )
    pd.testing.assert_frame_equal(
        model.evaluate_panel(fresh),
        model.transfer(fresh.iloc[:-3]).evaluate(fresh.iloc[-3:]),
    )
    pd.testing.assert_frame_equal(model.predict(), original)


def test_shifted_same_ids():
    """Replaces prior history and supports a strict subset of known IDs."""
    model = _fit()
    later = _series(start="2024-01-01")
    row = model.panel_predictions(later, windows=2, step=5)
    assert len(row) == 18
    recent = row[row.model == "recent"]
    np.testing.assert_allclose(
        recent.prediction, np.repeat(later.y.iloc[[51, 56]], 3)
    )
    regression = (
        model.get_model("ridge").subset(("a",)).replace_history(later.iloc[:-8])
    )
    expected = regression.predict()
    np.testing.assert_allclose(
        row[row.model == "ridge"].prediction.iloc[:3], expected.prediction
    )


def test_frozen_origins():
    """Earlier held-out forecasts cannot observe future target changes."""
    model = _fit()
    fresh = _series("new", "2023-02-01")
    actual = model.panel_predictions(fresh, windows=2)
    fresh.loc[56:, "y"] = 999
    changed = model.panel_predictions(fresh, windows=2)
    np.testing.assert_allclose(actual.prediction[:9], changed.prediction[:9])
    assert not np.allclose(actual.prediction[9:], changed.prediction[9:])


def test_late_observations():
    """Requires releases only for values used as history at each origin."""
    model = _fit()
    fresh = _series("new", "2023-02-01")
    fresh["available_at"] = fresh.ds
    fresh.loc[57:, "available_at"] = pd.Timestamp("2025-01-01")
    assert len(model.panel_predictions(fresh, windows=2)) == 18
    fresh.loc[56, "available_at"] = fresh.ds.iloc[57]
    with pytest.raises(ValueError):
        model.panel_predictions(fresh, windows=2)


def test_invalid_panels():
    """Rejects invalid evaluation grids before scoring."""
    model = _fit()
    later = _series(start="2024-01-01")
    other = _series("new", "2024-01-01")
    with pytest.raises(ValueError, match="precede"):
        model.evaluate_panel(_panel())
    with pytest.raises(ValueError, match="end"):
        model.evaluate_panel(pd.concat([later, other[:-1]]))
    with pytest.raises(ValueError, match="history"):
        model.panel_predictions(later, windows=20)
    with pytest.raises(ValueError):
        model.panel_predictions(later, windows=True)
    with pytest.raises(ValueError):
        model.evaluate_panel(later, step=0)


def test_static_features_and_known_timing():
    """Same-ID metadata stays fixed and future features require releases."""

    def features(data):
        return data.assign(
            cost=2.0,
            event=3.0,
            known_at=pd.Timestamp("2022-01-01"),
        )

    model = forecast.Predictor(3, known=["event"], static=["cost"]).fit(
        features(_panel()), models={"ridge": forecast.regression()}, windows=2
    )
    later = features(_series(start="2024-01-01"))
    assert len(model.panel_predictions(later)) == 6
    with pytest.raises(ValueError, match="Static"):
        model.panel_predictions(later.assign(cost=9))
    later.loc[59, "known_at"] = later.ds.iloc[57]
    with pytest.raises(ValueError):
        model.evaluate_panel(later)


@pytest.mark.parametrize("step", [1, 5])
def test_mixed_ids(step):
    """Scores rows across unequal groups after replaying both independently."""
    model = _fit()
    before = model.predict()
    current = _panel("2024-01-01")
    fresh = _series("c", "2024-01-01").iloc[10:].copy()
    fresh["y"] = 10 * fresh.y + 23
    mixed = pd.concat([current, fresh]).sample(frac=1, random_state=42)
    args = {"windows": 3, "step": step}
    rows = model.panel_predictions(mixed, **args)
    expected = pd.concat(
        [model.panel_predictions(part, **args) for part in (current, fresh)]
    ).sort_values(["origin", "model", "unique_id", "ds"], ignore_index=True)
    pd.testing.assert_frame_equal(rows, expected)
    scores = model.evaluate_panel(mixed, **args).set_index("model")
    mae = (rows.actual - rows.prediction).abs().groupby(rows.model).mean()
    np.testing.assert_allclose(scores.loc[mae.index, "mae"], mae)
    pd.testing.assert_frame_equal(model.predict(), before)


def test_mixed_id_checks():
    """Enforces current metadata, transfer vocabulary and release checks."""
    data = _panel()
    data["zone"] = data.unique_id.map({"a": "north", "b": "south"})
    model = forecast.Predictor(3, categorical=("zone",)).fit(
        data, models={"ridge": forecast.regression()}, windows=2
    )
    later = _series("a", "2024-01-01").assign(zone="north")
    fresh = _series("c", "2024-01-01").assign(zone="south")
    mixed = pd.concat([later, fresh], ignore_index=True)
    rows = model.panel_predictions(mixed, windows=2)
    assert len(rows) == 24
    with pytest.raises(ValueError, match="Static"):
        model.evaluate_panel(pd.concat([later.assign(zone="south"), fresh]))
    with pytest.raises(ValueError, match="unknown category"):
        model.evaluate_panel(pd.concat([later, fresh.assign(zone="west")]))
    mixed["available_at"] = mixed.ds
    mixed.loc[116, "available_at"] = fresh.ds.iloc[57]
    with pytest.raises(ValueError):
        model.evaluate_panel(mixed, windows=2)
    pd.testing.assert_frame_equal(
        model.panel_predictions(pd.concat([later, fresh]), windows=2), rows
    )
