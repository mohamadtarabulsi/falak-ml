# SPDX-License-Identifier: SUL-1.0
"""Tests that empty shelves are told apart from days without demand."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _shop(items=40, days=200, seed=0):
    """Simulates a shop with known demand that is sometimes sold out."""
    rng = np.random.default_rng(seed)
    day = np.arange(days)
    frames = []
    for index in range(items):
        level = np.exp(rng.uniform(1, 3.5))
        mean = level * (1 + 0.35 * np.sin(2 * np.pi * day / 7))
        demand = rng.poisson(mean * rng.gamma(4, 1 / 4, days))
        cover = 7 * rng.uniform(0.75, 1.3)
        stock, coming = round(level * cover), np.zeros(days + 4)
        sales, left = np.zeros((2, days))
        for step in day:
            stock += coming[step]
            sales[step] = min(demand[step], stock)
            stock -= sales[step]
            left[step] = stock
            if step % 4 == 0:
                position = stock + coming[step + 1 :].sum()
                coming[step + 3] += max(0, round(level * cover - position))
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"i{index:02}",
                    "ds": pd.date_range("2025-01-01", periods=days),
                    "y": sales,
                    "on_hand": left,
                    "demand": demand,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _days(values, stock):
    return pd.DataFrame(
        {
            "unique_id": "tea",
            "ds": pd.date_range("2025-01-01", periods=len(values)),
            "y": np.asarray(values, dtype=float),
            "on_hand": stock,
        }
    )


def test_cleaning_moves_sales_toward_the_true_demand():
    shop = _shop()
    result = forecast.clean_data(shop, stock="on_hand")
    cleaned = result.data["y"].to_numpy()
    out = (shop["on_hand"] == 0).to_numpy()
    empty = out & (shop["y"] == 0).to_numpy()
    part = out & (shop["y"] > 0).to_numpy()
    demand = shop["demand"].to_numpy(dtype=float)
    assert empty.sum() > 100 and part.sum() > 100
    assert np.isnan(cleaned[empty]).all()
    np.testing.assert_array_equal(cleaned[~out], shop["y"][~out])
    before, after = shop["y"][part] - demand[part], cleaned[part] - demand[part]
    # Raised sales are nearly unbiased, and closer to demand in total.
    assert before.sum() / demand[part].sum() < -0.2
    assert abs(after.sum() / demand[part].sum()) < 0.08
    assert np.abs(after).sum() < 0.9 * np.abs(before).sum()
    assert (cleaned[part] >= shop["y"][part]).all()


def test_every_change_is_listed():
    shop = _shop(items=5)
    result = forecast.clean_data(shop, stock="on_hand")
    old, new = shop["y"], result.data["y"]
    differs = ~((old == new) | (old.isna() & new.isna()))
    rows = result.changes["row"].to_numpy(dtype=int) - 1
    assert rows.tolist() == np.flatnonzero(differs).tolist()
    raised = (result.changes["action"] == "raised").to_numpy()
    np.testing.assert_allclose(
        result.changes["new"][raised].astype(float), new[rows[raised]]
    )
    assert result.changes["reason"][raised].str.contains("sold out").all()


@pytest.mark.parametrize(
    "flags",
    [
        ["yes", "no", "Yes", " no "],
        [True, False, True, False],
        ["in stock", "sold out", "In Stock", "out of stock"],
        ["12", "0", "1,000", "-1"],
        ["12", "sold out", "1,000", "0"],
        ["yes", "0", 7, "no"],
    ],
)
def test_stock_can_be_units_or_words(flags):
    values = [5, 0, 5, 0] * 10
    result = forecast.clean_data(_days(values, flags * 10), stock="on_hand")
    expected = np.where(np.arange(40) % 2, np.nan, 5.0)
    np.testing.assert_array_equal(result.data["y"], expected)


def test_unfinished_day_is_listed_once():
    stock = [5] * 59 + [0]
    data = _days([10] * 59 + [4], stock)
    now = data["ds"].iloc[-1] + pd.Timedelta(hours=9)
    changes = forecast.clean_data(data, stock="on_hand", as_of=now).changes
    assert changes["action"].tolist() == ["removed"]
    # The next morning the day is over, and 4 was the least that was wanted.
    now += pd.Timedelta(days=1)
    changes = forecast.clean_data(data, stock="on_hand", as_of=now).changes
    assert changes["action"].tolist() == ["raised"]
    assert changes["new"].iloc[0] > 9


def test_item_that_was_sold_out_for_weeks_can_be_saved(tmp_path):
    rng = np.random.default_rng(2)
    sales = pd.concat(
        [
            _days(rng.poisson(20, 120), 9).assign(unique_id=name)
            for name in ("milk", "tea")
        ],
        ignore_index=True,
    )
    gone = (sales["unique_id"] == "milk") & (sales["ds"] >= "2025-03-20")
    sales.loc[gone, ["y", "on_hand"]] = 0
    clean = forecast.clean_data(sales, stock="on_hand")
    predictor = forecast.Predictor(3, freq="D", max_gap=clean.longest_gap)
    models = {"mean": forecast.model("seasonal_mean", period=7)}
    predictor.fit(clean.data.drop(columns="on_hand"), models, windows=2)
    predictor.save(tmp_path / "shop.falak")
    again = forecast.Predictor.load(tmp_path / "shop.falak", trusted=True)
    found = again.predict()
    pd.testing.assert_frame_equal(found, predictor.predict())
    milk = found.loc[found["unique_id"] == "milk", "prediction"]
    assert milk.min() > 15


def test_a_zero_with_stock_stays_zero():
    values = [5, 0, 5, 0] * 10
    stock = [3, 8, 3, np.nan] * 10
    result = forecast.clean_data(_days(values, stock), stock="on_hand")
    np.testing.assert_array_equal(result.data["y"], values)
    assert result.changes.empty


def test_sold_out_day_uses_only_earlier_days():
    values = np.tile([10.0, 12, 9, 11, 30, 40, 20], 6)
    stock = np.full(42, 5.0)
    stock[30] = 0
    values[30] = 4
    late = values.copy()
    late[31:] = 500
    results = [
        forecast.clean_data(_days(data, stock), stock="on_hand", fix="none")
        for data in (values, late)
    ]
    first, second = (result.data["y"].iloc[30] for result in results)
    assert first == second > 4


def test_stock_that_was_never_counted_is_ignored():
    values = [5, 0, 5, 6] * 10
    result = forecast.clean_data(_days(values, 0), stock="on_hand")
    np.testing.assert_array_equal(result.data["y"], values)
    assert "ignored" in " ".join(result.findings["finding"])


def test_likely_gaps_are_only_reported_without_a_stock_column():
    rng = np.random.default_rng(0)
    values = rng.poisson(2, 200)
    values[[119, 128]] = 3
    values[120:128] = 0
    data = _days(values, 1).drop(columns="on_hand")
    result = forecast.clean_data(data)
    np.testing.assert_array_equal(result.data["y"], values)
    found = result.findings[result.findings["fix"] == "stockouts"]
    assert found["rows"].tolist() == [8]
    repaired = forecast.clean_data(data, fix=("auto", "stockouts"))
    assert np.flatnonzero(repaired.data["y"].isna()).tolist() == list(
        range(120, 128)
    )


def test_items_that_sell_rarely_raise_no_alarm():
    rng = np.random.default_rng(1)
    frames = [
        _days(rng.poisson(0.3, 300), 1).assign(unique_id=f"r{index}")
        for index in range(30)
    ]
    data = pd.concat(frames, ignore_index=True).drop(columns="on_hand")
    findings = forecast.clean_data(data).findings
    assert (findings["fix"] == "stockouts").sum() == 0


def test_wrong_stock_columns_are_explained():
    data = _days([5, 0, 5, 0] * 5, "maybe")
    with pytest.raises(ValueError, match="'maybe'.*yes and no"):
        forecast.clean_data(data, stock="on_hand")
    with pytest.raises(ValueError, match="No column 'left' for stock"):
        forecast.clean_data(data, stock="left")
