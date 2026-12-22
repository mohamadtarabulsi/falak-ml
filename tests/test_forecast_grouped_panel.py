# SPDX-License-Identifier: SUL-1.0
"""Grouped import, publication cutoffs and keyed forecast round trips."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _shop(shop, sku, region, count, offset):
    dates = pd.date_range("2025-01-01", periods=count + 2)
    sales = np.arange(count, dtype=float) + offset
    frame = pd.DataFrame(
        {
            "day": dates,
            "shop": shop,
            "sku": sku,
            "region": region,
            "units": np.r_[sales, np.nan, np.nan],
            "returns": np.r_[sales / 10, np.nan, np.nan],
            "sold_at": dates + pd.Timedelta(12, "h"),
            "closed_at": dates + pd.Timedelta(2, "D"),
            "discount": dates.day_of_week == 1,
            "known_at": "2024-12-31",
        }
    )
    frame["discount"] = frame["discount"].astype(int)
    frame.loc[count - 1, "sold_at"] = dates[count]
    frame.loc[count:, ["sold_at", "closed_at"]] = pd.NaT
    return frame


def _source():
    # Two keys would collide when joined with a hyphen.
    return pd.concat(
        [_shop("a-b", "c", "north", 25, 0), _shop("a", "b-c", "west", 30, 100)]
    ).sample(frac=1, random_state=4)


def _group(data):
    return forecast.read_grouped(
        data,
        time="day",
        groups=["shop", "sku"],
        targets=["units", "returns"],
        releases={"units": "sold_at", "returns": "closed_at"},
        static=["region"],
        known=["discount"],
    )


def test_components_retain_target_specific_releases_and_static_metadata():
    """Each group has its own time axis and component publication schedule."""
    data = _source()
    grouped = _group(data)
    assert isinstance(grouped, forecast.GroupedPanel)
    assert set(grouped.keys) == {("a-b", "c"), ("a", "b-c")}
    assert grouped.mapping["unique_id"].is_unique
    pd.testing.assert_frame_equal(
        grouped.mapping, _group(data.iloc[::-1]).mapping
    )
    for key, count, region in [
        (("a-b", "c"), 25, "north"),
        (("a", "b-c"), 30, "west"),
    ]:
        series = grouped.series(key)
        assert series.shape == (count, 2, 1)
        assert series.components == grouped.targets
        assert list(series.static.columns) == ["shop", "sku", "region"]
        assert series.static.values.tolist() == [[*key, region]] * 2
        assert series.dates.equals(pd.date_range("2025-01-01", periods=count))
        expected = data[data["shop"] == key[0]].dropna().sort_values("day")
        np.testing.assert_array_equal(
            series.to_wide(), expected[["units", "returns"]]
        )
        np.testing.assert_array_equal(
            series.available_at, expected[["sold_at", "closed_at"]]
        )
        features = grouped.restore(
            grouped.frame("returns", include_static=True)
        )
        features = features[features["shop"] == key[0]]
        assert features["region"].tolist() == [region] * (count + 2)
        assert features["y"].isna().sum() == 2
        np.testing.assert_array_equal(
            features["available_at"][:-2], expected["closed_at"]
        )


def _forecast(grouped):
    return forecast.run_independent(
        grouped.frame("units"),
        models={"last": forecast.seasonal(1)},
        known=grouped.known,
        freq=grouped.freq,
        horizon=2,
        windows=12,
        step=1,
        level=0.8,
    )


def test_csv_to_independent_forecasts_and_backtests(tmp_path):
    """Published history excludes a sale released exactly at each origin."""
    path = tmp_path / "orders.csv"
    data = _source()
    data.to_csv(path, index=False)
    grouped = _group(path)
    assert set(grouped.frame("units")) == {
        "unique_id",
        "ds",
        "y",
        "available_at",
        "discount",
        "known_at",
    }
    result = _forecast(grouped)
    future = grouped.restore(result.future)
    assert "unique_id" not in future
    last = future[future["model"] == "last"].sort_values(["shop", "ds"])
    assert list(zip(last["shop"], last["sku"], strict=True)) == [
        ("a", "b-c"),
        ("a", "b-c"),
        ("a-b", "c"),
        ("a-b", "c"),
    ]
    assert last["prediction"].tolist() == [128, 128, 23, 23]
    assert (
        last["ds"].tolist()
        == pd.to_datetime(
            ["2025-01-31", "2025-02-01", "2025-01-26", "2025-01-27"]
        ).tolist()
    )
    backtest = grouped.restore(result.backtest)
    joined = backtest.merge(
        data.rename(columns={"day": "ds"}),
        on=["shop", "sku", "ds"],
        validate="many_to_one",
    )
    assert len(joined) == len(backtest) > 0
    np.testing.assert_array_equal(joined["actual"], joined["units"])


def test_known_releases_are_checked_by_the_runner():
    data = _source()
    data.loc[data["units"].isna(), "known_at"] = "2025-01-26"
    with pytest.raises(ValueError, match="known_at"):
        _forecast(_group(data))


def test_restore_handles_arbitrary_index_order_and_retains_typed_keys():
    data = pd.DataFrame(
        {
            "ds": ["2025-01-01"] * 2,
            "sku": pd.array([2**60, 2**60 + 1], dtype="Int64"),
            "store": pd.Categorical(["x", "x"], categories=["x", "unused"]),
            "y": [5, 6],
        }
    )
    grouped = forecast.read_grouped(
        data, groups=["store", "sku"], targets=["y"]
    )
    expected = [2**60 + 1, 2**60, 2**60 + 1]
    selected = grouped.frame("y").iloc[[1, 0, 1]].copy()
    selected.index = [9, 9, 2]
    selected.insert(0, "model", "example")
    result = grouped.restore(selected)
    assert result.index.tolist() == [9, 9, 2]
    assert result.columns[:3].tolist() == ["model", "store", "sku"]
    assert result["sku"].tolist() == expected
    assert result["y"].tolist() == [6, 5, 6]
    assert result["available_at"].iloc[-1] == (
        pd.Timestamp("2025-01-02") - pd.Timedelta(1, unit="ns")
    )
    mapping = grouped.mapping
    mapping.loc[:, "sku"] = 0
    selected.loc[:, "y"] = 0
    assert grouped.restore(grouped.frame("y"))["y"].tolist() == [5, 6]
    assert grouped.series(("x", np.int64(2**60))).shape == (1, 1, 1)


def test_csv_lexical_ids_and_shared_utc_publication(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text(
        "ds,shop,y,available_at\n"
        "2024-02-01T03:00+03:00,001,10,2024-02-01T04:00+03:00\n"
        "2024-02-01T03:00+03:00,NA,5,2024-02-01T05:00+03:00\n",
        encoding="utf-8",
    )
    grouped = forecast.read_grouped(path, groups=["shop"], targets=["y"])
    assert grouped.keys == (("001",), ("NA",))
    series = grouped.series(("NA",))
    assert series.available_at.iloc[0, 0] == pd.Timestamp("2024-02-01 02:00")
    assert series.dates[0] == pd.Timestamp("2024-02-01")
    assert grouped.frame("y")["y"].tolist() == [10, 5]


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"groups": "shop"}, "sequence"),
        ({"groups": []}, "nonempty"),
        ({"targets": ["units", "units"]}, "distinct"),
        ({"groups": ["shop", "day"]}, "distinct"),
        ({"releases": "units"}, "distinct"),
        ({"releases": {"returns": "closed_at"}}, "each target"),
        ({"known": ["discount", "returns"]}, "distinct"),
        ({"static": ["shipping"]}, "Missing"),
        ({"static": ["discount"]}, "constant"),
        ({"known": ["discount"], "time": "known_at"}, "distinct"),
    ],
)
def test_invalid_role_assignments(changes, match):
    config = {
        "groups": ["shop", "sku"],
        "time": "day",
        "targets": ["units", "returns"],
    }
    with pytest.raises(ValueError, match=match):
        forecast.read_grouped(_source(), **{**config, **changes})


def test_grouped_validation_of_each_history():
    data = _shop("a", "b", "west", 8, 1)
    with pytest.raises(ValueError, match="Group.*matching observed"):
        _group(data.assign(returns=data["returns"].mask(data.index == 7)))
    with pytest.raises(ValueError, match="Group"):
        _group(data.drop(index=1))
    with pytest.raises(ValueError, match="Group"):
        _group(pd.concat([data, data]))
    with pytest.raises(ValueError, match="Group.*precede"):
        _group(data.assign(sold_at="2024-11-28"))
    with pytest.raises(ValueError, match="strings or only integers"):
        _group(data.assign(shop=[1, "1"] * 5))
    with pytest.raises(ValueError, match="strings or only integers"):
        _group(data.assign(shop=None))


def test_invalid_access_and_ambiguous_restorations():
    grouped = _group(_source())
    with pytest.raises(ValueError, match="Unknown target"):
        grouped.frame("missing")
    with pytest.raises(ValueError, match="boolean"):
        grouped.frame("units", include_static=1)
    with pytest.raises(ValueError, match="Unknown group"):
        grouped.series(("a", "bad"))
    with pytest.raises(ValueError, match="tuple"):
        grouped.series("a")
    with pytest.raises(ValueError, match="integers"):
        grouped.series(("a", False))
    data = grouped.frame("units")
    with pytest.raises(ValueError, match="including unique_id"):
        grouped.restore(data[["ds"]])
    with pytest.raises(ValueError, match="already contain"):
        grouped.restore(data.assign(shop="new"))
    with pytest.raises(ValueError, match="Unknown unique_id"):
        grouped.restore(data.assign(unique_id="a-b-c"))
