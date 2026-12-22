# SPDX-License-Identifier: SUL-1.0
"""Paired historical sensitivity, release rules and next-horizon forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.explain import explain


def _data(values):
    return pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=len(values)), "y": values}
    )


def test_direction_and_value_deltas_use_the_original_reference():
    data = _data([5, 8, 7, 9])
    result = explain(
        data,
        {"cycle": forecast.seasonal(2)},
        horizon=1,
        windows=1,
        lag_groups={"latest": [1], "earlier": [2]},
    )
    assert result.future.empty
    score = result.importance.set_index("group")
    assert score.loc["latest", "mean_abs_change"] == 0
    assert score.loc["latest", "direction_flip_rate"] == 0
    row = score.loc["earlier"]
    assert row["mae"] == 1 and row["perturbed_mae"] == 4
    assert row["miss_rate"] == 0 and row["perturbed_miss_rate"] == 1
    assert row["delta_mae"] == 3
    assert row["delta_miss_rate"] == row["direction_flip_rate"] == 1
    assert row["mean_abs_change"] == 3
    pair = result.backtest.set_index("group").loc["earlier"]
    assert pair["prediction"] == 8 and pair["perturbed"] == 5
    assert pair["change"] == -3 and pair["reference"] == 7
    assert pair["direction_changed"] and pair["perturbed_missed"]
    assert not pair["missed"]


def test_flat_predictions_and_improvements_are_retained():
    result = explain(
        _data([5, 7, 5]),
        {"carry": forecast.seasonal(1)},
        horizon=1,
        windows=1,
        live=True,
    )
    row = result.importance.iloc[0]
    assert row["group"] == "latest" and row["n"] == 1
    assert row["delta_mae"] == -2 and row["delta_miss_rate"] == -1
    assert row["direction_flip_rate"] == 1
    assert result.backtest["reference"].item() == 7
    future = result.future
    assert {"actual", "available_at", "absolute_error", "missed"}.isdisjoint(
        future.columns
    )
    assert future["prediction"].item() == 5
    assert future["perturbed"].item() == 7
    assert future["reference"].item() == 5
    assert future["direction_changed"].item()


def test_noncontiguous_lag_blocks_use_earlier_donors_per_series():
    data = _data([1, 2, 3, 4, 5, 6, 7, 8, 9])
    panel = pd.concat([data.assign(unique_id=i, y=data.y + i) for i in (0, 10)])
    original = panel.copy()
    result = explain(
        panel.iloc[::-1],
        {"cycle": forecast.seasonal(4)},
        horizon=4,
        windows=1,
        lag_groups={"blocks": [1, 4, np.int64(2)]},
    )
    pairs = result.backtest.sort_values(["unique_id", "horizon"])
    assert pairs["prediction"].tolist() == [2, 3, 4, 5, 12, 13, 14, 15]
    assert pairs["perturbed"].tolist() == [1, 3, 3, 3, 11, 13, 13, 13]
    assert result.importance["n"].tolist() == [2, 2, 2, 2]
    pd.testing.assert_frame_equal(panel, original)


def test_delayed_labels_never_enter_a_fit_or_change_its_reference():
    data = _data([10, 20, 30, 40, 50, 60])
    data["available_at"] = data.ds + np.timedelta64(1, "D")
    args = dict(models={"cycle": forecast.seasonal(2)}, horizon=2, windows=1)
    first = explain(data, **args).backtest
    assert first["bridge"].tolist() == [1, 1]
    assert first["train_end"].eq(data.ds.iloc[2]).all()
    assert first["reference"].tolist() == [30, 30]
    assert first["prediction"].tolist() == [30, 20]
    assert first["perturbed"].tolist() == [20, 20]
    data.loc[3:, "y"] = [100, 200, 300]
    second = explain(data, **args).backtest
    assert not first["absolute_error"].equals(second["absolute_error"])
    for name in ("reference", "prediction", "perturbed", "direction_changed"):
        pd.testing.assert_series_equal(first[name], second[name])


def test_feature_groups_delay_training_only_and_preserve_prediction_grid():
    data = _data([11, 22, 33, 44, 55, np.nan])
    data["available_at"] = data.ds + np.timedelta64(1, "D")
    data["known_at"] = data.ds.iloc[0]
    data["promo"] = [1, 2, 3, 4, 5, 6]
    data["price"] = [4, 3, 2, 1, 3, 2]
    data["fixed"] = [6, 5, 4, 3, 2, 1]
    calls = []

    def custom(history, future, *, freq):
        assert freq == "D" and "y" not in future
        assert future.attrs["forecast_origin"] == future.ds.iloc[1]
        calls.append((history.copy(), future.copy()))
        value = history.promo.iloc[-1]
        return future.assign(prediction=value + future.promo).iloc[::-1]

    result = explain(
        data,
        {"custom": custom},
        horizon=1,
        windows=1,
        known=["promo", "price", "fixed"],
        feature_groups={"offer": ["promo", "price"]},
        live=True,
    )
    assert len(calls) == 4
    for index in (0, 2):
        base, changed = calls[index], calls[index + 1]
        pd.testing.assert_frame_equal(base[1], changed[1])
        for key in ("ds", "y", "unique_id", "fixed"):
            pd.testing.assert_series_equal(base[0][key], changed[0][key])
    assert calls[1][0]["promo"].tolist() == [1, 1, 2]
    assert calls[1][0]["price"].tolist() == [4, 4, 3]
    assert calls[1][1]["promo"].tolist() == [4, 5]
    assert calls[3][0]["promo"].tolist() == [1, 1, 2, 3]
    assert calls[3][1]["promo"].tolist() == [5, 6]
    assert result.backtest["prediction"].item() == 8
    assert result.backtest["perturbed"].item() == 7
    assert result.future["prediction"].item() == 10
    assert result.future["perturbed"].item() == 9


def test_known_at_cutoff_is_enforced_before_perturbation():
    data = _data([2, 3, 4]).assign(promo=1)
    data["known_at"] = data.ds
    with pytest.raises(ValueError, match="strictly before"):
        explain(
            data,
            {"carry": forecast.seasonal(1)},
            horizon=1,
            windows=1,
            known=["promo"],
            feature_groups={"campaign": ["promo"]},
        )


def test_overlapping_origins_match_standard_backtest_and_live_prediction():
    data = _data(np.arange(32) % 7)
    args = dict(
        models={
            "original_0": forecast.regression(),
            "modified_0_0": forecast.seasonal(3),
        },
        horizon=3,
        max_history=19,
    )
    past = forecast.backtest(data, windows=3, step=1, level=None, **args)
    future = forecast.predict(data, **args)
    result = explain(
        data,
        **args,
        windows=3,
        step=1,
        lag_groups={"near": [1], "week": [7]},
        live=True,
    )
    assert len(result.importance) == 12
    assert result.importance["n"].eq(3).all()
    keys = ["model", "unique_id", "origin", "ds", "horizon"]
    for pairs, baseline in ((result.backtest, past), (result.future, future)):
        expected = baseline.set_index(keys).sort_index()
        for _, rows in pairs.groupby("group"):
            observed = rows[baseline.columns].set_index(keys).sort_index()
            pd.testing.assert_frame_equal(observed, expected)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"live": 1}, "boolean"),
        ({"windows": False}, "positive integer"),
        ({"lag_groups": {}}, "mapping"),
        ({"lag_groups": {" ": [1]}}, "group name"),
        ({"lag_groups": {"block": []}}, "sequence"),
        ({"lag_groups": {"block": [1, 1]}}, "Duplicate lags"),
        ({"lag_groups": {"block": [True]}}, "positive integer"),
        ({"lag_groups": {"block": [0]}}, "positive integer"),
        ({"lag_groups": {"block": [2]}, "max_history": 2}, "earlier"),
        ({"feature_groups": {"signal": ["y"]}}, "known covariates"),
        ({"feature_groups": {"signal": "x"}}, "sequence"),
        (
            {"lag_groups": {"test": [1]}, "feature_groups": {"test": ["x"]}},
            "Duplicate group name",
        ),
    ],
)
def test_invalid_experiments(options, message):
    args = {"windows": 1, "horizon": 1, **options}
    with pytest.raises(ValueError, match=message):
        explain(_data([1, 2, 3, 4]), {"carry": forecast.seasonal(1)}, **args)


@pytest.mark.parametrize("targets", [[1e308, -1e308, 0], [0, 0, 1e308, 1e308]])
def test_overflow_is_reported(targets):
    with pytest.raises(ValueError, match="numeric range"):
        explain(
            _data(targets),
            {"carry": forecast.seasonal(1)},
            windows=len(targets) - 2,
            horizon=1,
        )
