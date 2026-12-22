# SPDX-License-Identifier: SUL-1.0
"""Tests forecasts of new products against planted launches."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _launch_data as launch_data
from falak_ml.forecast import _launch_models as launch_models
from falak_ml.forecast import _launch_test as launch_test
from falak_ml.tables import _columns

_FIRST = pd.Timestamp("2024-01-01")
_DAYS = 420
_WEEK = np.array([0.6, 0.7, 0.8, 1.0, 1.2, 1.6, 1.1])
_BRANDS = {"alpha": 24.0, "beta": 12.0, "gamma": 4.0}


def _level(items):
    """Returns the planted sales of an average day."""
    return items["brand"].map(_BRANDS) * np.sqrt(10 / items["price"])


def _items(count, seed=0, prefix="old"):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "unique_id": [f"{prefix}{number}" for number in range(count)],
            "brand": rng.choice([*_BRANDS], count),
            "price": rng.uniform(5, 40, count).round(2),
            "color": rng.choice(["red", "blue"], count),
        }
    )


def _start(age):
    """Returns the planted course after a launch: a peak, then a level."""
    return 1 + 1.5 * np.exp(-age / 6)


def _sell(items, launch, noise=0.3, seed=1):
    """Sells each product from its launch to the last day."""
    rng = np.random.default_rng(seed)
    luck = rng.lognormal(-(noise**2) / 2, noise, len(items))
    days = np.arange(_DAYS)
    parts = []
    for name, level, first in zip(
        items["unique_id"], _level(items) * luck, launch
    ):
        age = np.arange(_DAYS - first)
        mean = level * _start(age) * _WEEK[days[first:] % 7]
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": _FIRST + pd.to_timedelta(days[first:], "D"),
                    "y": rng.poisson(mean),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(name="shop", scope="module")
def _shop():
    """Sales of 150 past launches and 60 products that will be new."""
    old = _items(150)
    launch = np.random.default_rng(2).integers(-40, 370, len(old)).clip(0)
    new = _items(60, 3, "new")
    return _sell(old, launch), old, new, launch


@pytest.fixture(name="result", scope="module")
def _result(shop):
    sales, old, new, _ = shop
    return forecast.forecast_new_items(sales, pd.concat([old, new]), 28)


def _truth(items, days):
    """Returns the planted average of the total from the last day on."""
    age = np.arange(days)
    return _level(items) * (_start(age) * _WEEK[(_DAYS + age) % 7]).sum()


def test_planted_details_are_found(shop, result):
    _, _, new, _ = shop
    table = result.table.set_index("unique_id").loc[new["unique_id"]]
    truth = _truth(new, 28).to_numpy()
    assert np.abs(table["expected"] - truth).sum() / truth.sum() < 0.12
    board = result.leaderboard().set_index("model")["error"]
    # A third of what the average gets wrong is luck.
    assert board.iloc[0] < 0.6 * board["average"]
    assert board["category"] < board["average"]
    assert board.is_monotonic_increasing


def test_forecast_starts_today_and_follows_the_week(result):
    future = result.future[result.future["unique_id"] == "new0"]
    assert future["ds"].iloc[0] == _FIRST + pd.Timedelta(_DAYS, "D")
    assert len(future) == 28
    late = future["prediction"].to_numpy()[14:28].reshape(2, 7).mean(axis=0)
    week = np.roll(_WEEK, -(_DAYS % 7))
    assert np.corrcoef(late, week)[0, 1] > 0.98
    row = result.table.set_index("unique_id").loc["new0"]
    assert row["expected"] == pytest.approx(future["prediction"].sum())
    assert (future["lower"] <= future["prediction"]).all()


def test_ranges_hold_as_many_launches_as_promised(shop):
    sales, old, _, _ = shop
    new = _items(400, 4, "new")
    result = forecast.forecast_new_items(
        sales, pd.concat([old, new]), 28, models="linear", level=0.8
    )
    table = result.table.set_index("unique_id").loc[new["unique_id"]]
    rng = np.random.default_rng(5)
    luck = rng.lognormal(-0.045, 0.3, len(new))
    sold = rng.poisson(_truth(new, 28) * luck)
    inside = (table["lower"] <= sold) & (sold <= table["upper"])
    assert 0.72 < inside.mean() < 0.9
    assert (sold < table["lower"]).mean() > 0.03
    assert (sold > table["upper"]).mean() > 0.03


def test_first_sales_reveal_the_launch(shop):
    sales, old, _, launch = shop
    found = launch_data.read(sales, old, 28, None)
    start = pd.Series(found.start, found.ids)[old["unique_id"]].to_numpy()
    # Sales on the first days may come from an older product.
    assert (start[launch == 0] == launch_data.UNKNOWN).all()
    late = launch > 10
    assert np.mean(np.abs(start[late] - launch[late]) <= 1) > 0.95


def test_season_is_not_confused_with_launches():
    # Every launch is on a Saturday, so the first days are the best of a week.
    old = _items(80, 6)
    launch = 7 * np.random.default_rng(7).integers(1, 50, len(old)) + 5
    found = launch_data.read(_sell(old, launch, 0.1), old, 28, None)
    factor = launch_data.season(found, found.now, 28)[:7]
    # The data starts on a Saturday.
    week = np.roll(_WEEK / _WEEK.mean(), -5)
    assert factor == pytest.approx(week, rel=0.03)


def test_past_tests_never_see_later_sales(shop):
    sales, old, _, _ = shop

    def compare(table):
        found = launch_data.read(table, old, 28, None)
        columns = _columns.inspect(found.items, {})
        lineup = launch_models.Lineup.read(["linear", "forest"], True)
        return launch_test.compare(found, columns, lineup, 28, 28)

    honest = compare(sales)
    until = np.unique(honest.until)[2]
    other = sales.copy()
    later = other["ds"] >= _FIRST + pd.Timedelta(int(until), "D")
    # The first sale of each launch stays, so the same launches are found.
    later &= other["y"] > 0
    other.loc[later, "y"] = other.loc[later, "y"] * 7 + 3
    changed = compare(other)
    early = honest.until <= until
    assert early.sum() > 20 and (~early).sum() > 20
    for name, values in honest.expected.items():
        assert np.array_equal(values[early], changed.expected[name][early])
        assert not np.allclose(values[~early], changed.expected[name][~early])
    assert np.array_equal(honest.factor[early], changed.factor[early])


def test_own_sales_take_over(shop):
    sales, old, new, _ = shop
    young = new.iloc[:3].assign(unique_id=["quick", "slow", "usual"])
    young["brand"], young["price"] = "beta", 10.0
    parts = [sales]
    for name, times, days in (("quick", 4, 3), ("slow", 0.2, 21)):
        launch = [_DAYS - days]
        own = _sell(young[young["unique_id"] == name], launch, 0.0)
        parts.append(own.assign(y=(own["y"] * times).round()))
    result = forecast.forecast_new_items(
        pd.concat(parts), pd.concat([old, young]), 28, models="linear"
    )
    table = result.table.set_index("unique_id")
    assert table.loc["usual", "sold"] == 0
    assert table.loc["quick", "periods_on_sale"] == 3

    def level(name, age):
        course = _start(np.arange(28)).sum() / _start(np.arange(28) + age).sum()
        wanted = table.loc[name, "expected"] * course
        return wanted / table.loc["usual", "expected"]

    # Three good days count for something, three bad weeks for nearly all.
    assert 2 < level("quick", 3) < 5.5
    assert 0.18 < level("slow", 21) < 0.4


def test_own_sales_count_only_once(shop):
    sales, old, new, _ = shop
    young = new.iloc[:1].assign(unique_id="young", price=77.0)
    own = _sell(young, [_DAYS - 20]).assign(y=5000)
    calls = []

    def spy(inputs, curves, wanted):
        # Knows the truth, so that it is chosen.
        calls.append((curves.max() > 3000, wanted["price"]))
        assert len(inputs) == len(curves)
        course = _start(np.arange(curves.shape[1]))
        return np.outer(_level(wanted.astype({"brand": str})), course)

    products = pd.concat([old, young, new.iloc[:2]])
    both = pd.concat([sales, own])
    forecast.forecast_new_items(both, products, 28, models={"spy": spy})
    # Its sales teach the forecast of other products, not its own.
    assert [taught for taught, price in calls if 77 in set(price)] == [False]
    assert calls[-2][0]


def test_level_is_a_weighted_ratio():
    rng = np.random.default_rng(8)
    sold, guess = rng.poisson(4.0, (5, 6)) * 1.0, rng.gamma(2, 2, (5, 6))
    sold[1, 2] = np.nan
    track = launch_test.Track(sold, guess, 3, weight=2.5)
    for row in range(5):
        top, bottom = 2.5, 2.5
        for period in range(6):
            if np.isfinite(sold[row, period]):
                top += 0.8 ** (5 - period) * sold[row, period]
                bottom += 0.8 ** (5 - period) * guess[row, period]
        assert track.level(sold, guess)[row] == pytest.approx(top / bottom)
    assert (track.level(sold[:, :0], guess[:, :0]) == 1).all()


def test_sold_out_days_are_not_zero_sales(shop):
    sales, old, new, _ = shop
    young = new.iloc[:1].assign(unique_id="young", brand="alpha")
    own = _sell(young, [_DAYS - 20], 0.0)
    empty = np.arange(20) % 2 == 1
    products = pd.concat([old, young])

    def expected(y):
        both = pd.concat([sales, own.assign(y=y)])
        result = forecast.forecast_new_items(
            both, products, 28, models="linear"
        )
        return result.table.set_index("unique_id").loc["young", "expected"]

    honest = expected(own["y"])
    blank = expected(own["y"].mask(empty))
    assert blank == pytest.approx(honest, rel=0.2)
    assert expected(own["y"].mask(empty, 0)) < 0.6 * blank


def test_paths_feed_an_order_plan(shop):
    sales, old, new, _ = shop
    today = _FIRST + pd.Timedelta(_DAYS, "D")
    products = pd.concat([old.assign(launch=pd.NaT), new.iloc[:2]])
    products.loc[products["unique_id"] == "new1", "launch"] = (
        today + pd.Timedelta(10, "D")
    )
    result = forecast.forecast_new_items(sales, products, 28, models="linear")
    paths = result.paths()
    both = paths[paths["unique_id"].isin(["new0", "new1"])]
    total = both.groupby(["unique_id", "ds"])["prediction"].mean().unstack(0)
    assert (total["new1"].iloc[:10] == 0).all()
    assert total["new1"].iloc[10:].min() > 0
    assert (both["prediction"] % 1 == 0).all()
    first = result.future[result.future["unique_id"] == "new0"]
    assert total["new0"].sum() == pytest.approx(
        first["prediction"].sum(), rel=0.01
    )
    second = result.future[result.future["unique_id"] == "new1"]
    assert second["ds"].iloc[0] == today + pd.Timedelta(10, "D")
    stock = pd.DataFrame({"unique_id": ["new0", "new1"], "on_hand": 0})
    plan = forecast.order_plan(both, stock, lead_time=5, review_every=7)
    assert set(plan.table["unique_id"]) == {"new0", "new1"}


def test_similar_launches_share_the_brand(shop, result):
    _, old, new, _ = shop
    similar = result.similar(3)
    counts = similar["unique_id"].value_counts()
    assert set(new["unique_id"]) <= set(counts.index) and (counts == 3).all()
    brand = pd.concat([old, new]).set_index("unique_id")["brand"]
    same = (
        brand[similar["similar"]].values == brand[similar["unique_id"]].values
    )
    assert same.mean() > 0.95
    assert not (similar["similar"] == similar["unique_id"]).any()


def test_predict_and_reopen_give_the_same(shop, result, tmp_path):
    _, _, new, _ = shop
    result.save(tmp_path / "new.falak")
    with pytest.raises(ValueError, match="trusted"):
        forecast.NewItemForecast.load(tmp_path / "new.falak")
    again = forecast.NewItemForecast.load(tmp_path / "new.falak", trusted=True)
    pd.testing.assert_frame_equal(again.future, result.future)
    more = again.predict(new.iloc[:4].assign(unique_id=[*"abcd"]))
    wanted = result.table[result.table["unique_id"].isin(new["unique_id"][:4])]
    assert [*more.table["unique_id"]] == [*"abcd"]
    assert more.table["expected"].to_numpy() == pytest.approx(
        wanted["expected"].to_numpy()
    )
    assert "4 products" in more.report()
    with pytest.raises(ValueError, match="new0 was already there"):
        again.predict(new)
    with pytest.raises(ValueError, match="columns .'price'"):
        again.predict(new.assign(unique_id=new.index).drop(columns="price"))
    with pytest.raises(ValueError, match="no rows"):
        again.predict(new.iloc[:0])
    forecast.save_object({}, tmp_path / "other")
    with pytest.raises(ValueError, match="saved NewItemForecast"):
        forecast.NewItemForecast.load(tmp_path / "other", trusted=True)


def test_own_models_join_the_comparison(shop):
    sales, old, new, _ = shop

    def flat(inputs, curves, wanted):
        assert len(inputs) == len(curves)
        return np.zeros((len(wanted), curves.shape[1]))

    products = pd.concat([old, new]).drop(columns=["brand", "color"])
    result = forecast.forecast_new_items(
        sales,
        products,
        28,
        models={"ridge": linear_model.Ridge(), "flat": flat},
    )
    board = result.leaderboard().set_index("model")
    assert set(board.index) == {"average", "category", "ridge", "flat", "blend"}
    assert board.loc["flat", "error"] == pytest.approx(1)
    assert board.loc["flat", "bias"] == pytest.approx(-1)

    with pytest.raises(ValueError, match="flat must return 28 numbers|rows of"):
        forecast.forecast_new_items(
            sales, products, 28, models={"flat": lambda x, y, z: y[:1, :3]}
        )


def test_report_says_when_details_do_not_help(shop):
    sales, old, new, _ = shop
    result = forecast.forecast_new_items(
        sales,
        pd.concat([old, new]),
        28,
        models={"bad": lambda inputs, curves, new: np.zeros((len(new), 28))},
    )
    assert "No model that uses all details beat" in result.report()
    assert result.leaderboard()["model"].iloc[-1] == "bad"


def test_a_detail_from_the_future_raises_a_warning(shop):
    sales, old, new, launch = shop
    start = sales["unique_id"].map(dict(zip(old["unique_id"], launch)))
    age = (sales["ds"] - _FIRST).dt.days - start
    total = sales["y"].where(age < 28, 0).groupby(sales["unique_id"]).sum()
    products = pd.concat([old, new])
    products["first_month"] = products["unique_id"].map(total)
    with pytest.warns(forecast.LeakageWarning, match="first_month"):
        forecast.forecast_new_items(sales, products, 28, models="linear")


def test_nothing_known_about_the_products(shop):
    sales, _, _, _ = shop
    young = _sell(_items(1, 9, "young"), [_DAYS - 9], 0.0)
    result = forecast.forecast_new_items(pd.concat([sales, young]), None, 28)
    assert [*result.leaderboard()["model"]] == ["average"]
    assert "young0" in set(result.table["unique_id"])
    assert "Nothing is known" in result.report()
    with pytest.raises(ValueError, match="table with details"):
        result.similar()


def test_input_order_ids_and_gaps_do_not_matter(shop):
    sales, old, new, _ = shop
    products = pd.concat([old, new.iloc[:5]])
    numbers = {
        name: 1000 + row for row, name in enumerate(products["unique_id"])
    }
    products.loc[products.index[::9], "price"] = np.nan
    products["constant"] = 1
    before = sales.copy(), products.copy()
    first = forecast.forecast_new_items(sales, products, 14, models="linear")
    pd.testing.assert_frame_equal(sales, before[0])
    pd.testing.assert_frame_equal(products, before[1])
    renamed = products.assign(unique_id=products["unique_id"].map(numbers))
    mixed = sales.assign(unique_id=sales["unique_id"].map(numbers))
    second = forecast.forecast_new_items(
        mixed.sample(frac=1, random_state=0), renamed, 14, models="linear"
    )
    wanted = first.table["expected"].set_axis(
        first.table["unique_id"].map(numbers).astype(str)
    )
    found = second.table.set_index("unique_id")["expected"]
    assert found[wanted.index].to_numpy() == pytest.approx(
        wanted.to_numpy(), rel=0.02
    )
    assert "constant has the same value in every row" in first.report()


def test_files_give_the_same_as_tables(shop, tmp_path):
    sales, old, new, launch = shop
    products = pd.concat([old, new.iloc[:3]])
    days = np.r_[launch, _DAYS, _DAYS + 5, -400]
    products["launch"] = _FIRST + pd.to_timedelta(days, "D")
    products.loc[products["unique_id"].isin(["old3", "new0"]), "launch"] = None
    sales.to_csv(tmp_path / "sales.csv", index=False)
    products.to_csv(tmp_path / "products.csv", index=False)
    settings = dict(horizon=14, models="linear")
    table = forecast.forecast_new_items(sales, products, **settings).table
    files = [tmp_path / "sales.csv", tmp_path / "products.csv"]
    found = forecast.forecast_new_items(*files, **settings).table
    pd.testing.assert_frame_equal(found, table, check_dtype=False)
    start = table.set_index("unique_id")["launch"]
    today = _FIRST + pd.Timedelta(_DAYS, "D")
    # A launch date that is blank or long ago means today without sales.
    assert start["new0"] == start["new2"] == today
    assert start["new1"] == today + pd.Timedelta(5, "D")


@pytest.mark.parametrize("kind", ["steps", "weeks", "months"])
def test_other_calendars(shop, kind):
    sales, old, new, _ = shop
    step = (sales["ds"] - _FIRST).dt.days
    if kind == "steps":
        table, last = sales.assign(ds=step), _DAYS
    else:
        rule = {"weeks": "W-SUN", "months": "MS"}[kind]
        dates = pd.date_range(_FIRST, periods=_DAYS, freq=rule)
        table = sales.assign(ds=dates[step])
        last = pd.date_range(_FIRST, periods=_DAYS + 1, freq=rule)[-1]
    result = forecast.forecast_new_items(
        table, pd.concat([old, new.iloc[:2]]), 6, models="linear"
    )
    assert result.future["ds"].iloc[0] == last
    assert result.future.groupby("unique_id")["ds"].nunique().eq(6).all()


def test_wrong_input_says_what_to_do(shop):
    sales, old, new, _ = shop
    products = pd.concat([old, new])

    def fails(match, table=sales, items=products, horizon=28, **options):
        with pytest.raises(ValueError, match=match):
            forecast.forecast_new_items(table, items, horizon, **options)

    fails("needs the columns .'y'", sales.drop(columns="y"))
    fails("no rows", sales.iloc[:0])
    fails("two rows for", pd.concat([sales, sales.iloc[:1]]))
    fails("below zero", sales.assign(y=-1.0))
    fails("columns .'unique_id'", items=old.drop(columns="unique_id"))
    fails("two rows for old0", items=pd.concat([old, old.iloc[:1]]))
    fails("positive integer", horizon=0)
    fails("between 0 and 1", level=80)
    fails("No model 'magic'", models="magic")
    fails("must be a name", models={"mine": 3})
    fails("reserved", models={"blend": linear_model.Ridge()})
    fails("Expected roles", roles={"brand": "words"})
    early = sales["ds"] < _FIRST + pd.Timedelta(60, "D")
    fails("earlier launches have", sales[early])
    settled = sales[sales["unique_id"].isin(old["unique_id"][:5])]
    fails("Found no new products", settled, old.iloc[:5], 5)


def test_models_are_listed():
    table = forecast.new_item_models()
    assert {"name", "description", "extra", "default"} == set(table.columns)
    assert table.set_index("name")["default"].drop("nearest").all()


def test_category_average_by_hand():
    inputs = pd.DataFrame({"kind": pd.Categorical([*"aaabbbccc"] * 2)})
    size = inputs["kind"].map({"a": 1.0, "b": 10.0, "c": 100.0}).astype(float)
    curves = np.outer(size, [2.0, 1.0])
    assert launch_models.telling(inputs, curves) == "kind"
    lineup = launch_models.Lineup.read(None, True).only("category")
    new = inputs.iloc[[0, 8]]
    found = lineup.predict(inputs, curves, new)["category"]
    usual = curves.mean(axis=0)
    assert found[0] == pytest.approx((6 * curves[0] + 5 * usual) / 11)
    assert found[1] == pytest.approx((6 * curves[8] + 5 * usual) / 11)


def test_forest_averages_what_it_calls_similar():
    rng = np.random.default_rng(10)
    inputs = pd.DataFrame({"size": rng.uniform(size=60)})
    curves = rng.poisson(20 * inputs[["size"]].to_numpy(), (60, 4)) * 1.0
    new = pd.DataFrame({"size": [0.1, 0.9]})
    weight = launch_models.alike(inputs, curves, new)
    lineup = launch_models.Lineup.read("forest", True).only("forest")
    assert weight.sum(axis=1) == pytest.approx(1)
    assert lineup.predict(inputs, curves, new)["forest"] == pytest.approx(
        weight @ curves
    )
