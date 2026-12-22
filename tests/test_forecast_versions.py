# SPDX-License-Identifier: SUL-1.0
"""Forecasts from figures that were corrected after their first release."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_DAY = pd.Timedelta(1, "D")
_ROLES = dict(known=["price"], past=["visits"], sample_weight="weight")


def _table(seed: int = 3) -> pd.DataFrame:
    """Two stores with one to three versions of every day, in random order.

    Later versions come out at midnight, exactly when a forecast starts.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for store, days in (("a", 45), ("b", 41)):
        for day in range(days):
            date = pd.Timestamp("2025-01-01") + day * _DAY
            wait = pd.Timedelta(int(rng.integers(2, 60)), "h")
            early = pd.Timedelta(int(rng.integers(150, 200)), "h")
            for version in range(int(rng.integers(1, 4))):
                sent = date + wait + version * 3 * _DAY
                planned = date - early + version * 2 * _DAY
                rows.append(
                    {
                        "unique_id": store,
                        "ds": date,
                        "y": 20 + day % 7 + rng.normal(),
                        "visits": rng.normal(),
                        "weight": rng.uniform(1, 2),
                        "available_at": sent.ceil("D") if version else sent,
                        "price": rng.normal(),
                        "known_at": planned.ceil("D") if version else planned,
                    }
                )
    return pd.DataFrame(rows).sample(frac=1, random_state=seed)


def _snapshot(table: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Reads the table by hand as it stood just before origin."""
    rows = {}
    for row in table.to_dict("records"):
        rows.setdefault((row["unique_id"], row["ds"]), []).append(row)
    result = []
    for versions in rows.values():
        merged = dict(versions[0])
        for clock, names in (
            ("available_at", ("y", "visits", "weight")),
            ("known_at", ("price",)),
        ):
            order = sorted(versions, key=lambda row, by=clock: row[by])
            public = [row for row in order if row[clock] < origin] or order[:1]
            merged.update({name: public[-1][name] for name in names})
            merged[clock] = order[0][clock]
        result.append(merged)
    return pd.DataFrame(result)


def _model(strategy: str = "direct"):
    return forecast.regression(
        lags=(1, 2), windows=(3,), ewm=(), strategy=strategy
    )


def _by_hand(table, model, origin, **roles):
    """Fits on the snapshot of one day, which has a single row per date."""
    rows = _snapshot(table, origin)
    past = rows[rows["ds"] < origin]
    fitted = forecast.fit_delayed(
        past, model, origin=origin, horizon=3, **roles
    )
    future = None
    if roles:
        plan = rows[["unique_id", "ds", "price", "known_at"]]
        future = fitted.make_future_dataframe().merge(plan)
    return fitted.predict(future=future)


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_backtest_reads_each_version_on_its_own_day(strategy: str) -> None:
    """Every origin must equal a fit on that day's snapshot of the table."""
    table, model = _table(), _model(strategy)
    roles = {} if strategy == "recursive" else _ROLES
    origins = pd.date_range("2025-02-01", periods=4, freq="2D")
    result = forecast.backtest_staggered(
        table, model, horizon=3, cutoffs=origins, **roles
    )
    assert result.groupby("origin").size().tolist() == [6] * 4
    for origin, rows in result.groupby("origin"):
        expected = _by_hand(table, model, origin, **roles)
        pd.testing.assert_frame_equal(
            rows[expected.columns].reset_index(drop=True), expected
        )
    newest = table.sort_values("available_at").drop_duplicates(
        ["unique_id", "ds"], keep="last"
    )
    scored = result.merge(newest, on=["unique_id", "ds"])
    assert (scored["actual"] == scored["y"]).all()
    assert (scored["available_at_x"] == scored["available_at_y"]).all()


def test_later_versions_leave_earlier_forecasts_alone() -> None:
    """The bits of a forecast can't depend on what is published after it."""
    table = _table()
    options = dict(horizon=3, windows=8, step=1, **_ROLES)
    order = ["unique_id", "origin", "ds"]
    before = forecast.backtest_staggered(table, _model(), **options)
    before = before.sort_values(order)
    for origin in sorted(before["origin"].unique())[2:9:3]:
        changed = table.copy()
        late = changed["available_at"] >= origin
        changed.loc[late, ["y", "visits", "weight"]] *= 1000
        changed.loc[changed["known_at"] >= origin, "price"] = 1e6
        after = forecast.backtest_staggered(changed, _model(), **options)
        after = after.sort_values(order)
        old = before["origin"].to_numpy() <= origin
        assert (
            before["prediction"][old].to_numpy().tobytes()
            == after["prediction"][old].to_numpy().tobytes()
        )
        assert not before["prediction"].equals(after["prediction"])


@pytest.mark.parametrize("roles", [{}, dict(known=["price"], past=["visits"])])
def test_run_compares_models_on_what_was_public(roles) -> None:
    """Each window must equal a forecast from that day's snapshot."""
    table = _table()
    table = table[table["ds"] < "2025-02-11"]
    late = table["ds"] >= "2025-02-08"
    table.loc[late, ["y", "available_at"]] = np.nan, pd.NaT
    models = {"direct": _model(), "stacked": _model("stacked")}
    options = dict(horizon=3, select=False, ensemble=False, level=None)
    result = forecast.run(table, models, windows=4, step=2, **options, **roles)
    pd.testing.assert_frame_equal(
        result.backtest,
        forecast.backtest(
            table, models, horizon=3, windows=4, step=2, level=None, **roles
        ),
    )
    parts = [*result.backtest.groupby("origin"), (None, result.future)]
    assert len(parts) == 5
    for _, rows in parts:
        origin = rows["origin"].iloc[0]
        single = _snapshot(table.dropna(subset="y"), origin)
        blank = _snapshot(table.assign(available_at=table["ds"]), origin)
        blank = blank[blank["ds"].between(origin, origin + 2 * _DAY)]
        single = single[single["ds"] < origin]
        single = pd.concat([single, blank.assign(y=np.nan)])
        expected = forecast.predict(single, models, horizon=3, **roles)
        pd.testing.assert_frame_equal(
            rows[expected.columns].reset_index(drop=True), expected
        )
    newest = table.sort_values("available_at").drop_duplicates(
        ["unique_id", "ds"], keep="last"
    )
    scored = result.backtest.merge(newest, on=["unique_id", "ds"])
    assert (scored["actual"] == scored["y"]).all()


def test_live_forecast_uses_the_newest_public_version() -> None:
    """The same rows give a live forecast without a snapshot by hand."""
    table = _table()
    table = table[table["ds"] < "2025-02-11"]
    expected = forecast.predict_staggered(
        _snapshot(table, pd.Timestamp("2025-02-11")), _model(), horizon=2
    )
    result = forecast.predict_staggered(table, _model(), horizon=2)
    assert result["origin"].eq("2025-02-11").all()
    pd.testing.assert_frame_equal(result, expected)


def test_update_replaces_corrected_figures(tmp_path) -> None:
    """Corrections of old days and new days arrive in the same table."""
    table = _table()
    first, second = pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-06")
    model = forecast.fit_delayed(
        table[table["ds"] < first], _model(), origin=first, horizon=3
    )
    path = tmp_path / "stores.falak"
    model.save(path)
    model = forecast.DelayedPredictor.load(path)
    pd.testing.assert_frame_equal(
        model.predict(), _by_hand(table, _model(), first)
    )
    model.update(table[table["ds"] < second], origin=second)
    model.save(path)
    model = forecast.DelayedPredictor.load(path)
    pd.testing.assert_frame_equal(
        model.predict(), _by_hand(table, _model(), second)
    )
    # The saved file keeps every version, so old issues can be replayed.
    past = model.backtest(cutoffs=[first - 4 * _DAY])
    expected = _by_hand(table, _model(), first - 4 * _DAY)
    np.testing.assert_array_equal(past["prediction"], expected["prediction"])


def test_delayed_fit_reads_inputs_of_rows_with_a_late_label(tmp_path) -> None:
    """An input can be public although the y in its row is not."""
    table = _table()
    measured = table.assign(
        price=table["price"] + 1, known_at=table["ds"] + 5 * _DAY
    )
    table = pd.concat([table, measured.drop_duplicates(["unique_id", "ds"])])
    origin = pd.Timestamp("2025-02-05")
    past = table[table["ds"] < origin]
    model = forecast.fit_delayed(
        past, _model(), origin=origin, horizon=3, **_ROLES
    )
    path = tmp_path / "stores.falak"
    model.save(path)
    model = forecast.DelayedPredictor.load(path)
    plan = _snapshot(table, origin)[["unique_id", "ds", "price", "known_at"]]
    future = model.make_future_dataframe().merge(plan)
    pd.testing.assert_frame_equal(
        model.predict(future=future),
        _by_hand(table, _model(), origin, **_ROLES),
    )
    # The file holds nothing that was still unpublished.
    held = json.loads(zipfile.ZipFile(path).read("delayed.json"))["history"]
    rows = pd.DataFrame(held["data"], columns=held["columns"])
    assert (rows[["available_at", "known_at"]] < origin.isoformat()).all(
        axis=None
    )


def test_versions_of_inputs_alone_need_no_label_times() -> None:
    """A weather forecast changes daily while sales have one figure."""
    table = _table().drop(columns=["available_at", "visits", "weight"])
    table["y"] = table["ds"].dt.day % 7 * 1.0
    origin = pd.Timestamp("2025-02-05")
    result = forecast.backtest_staggered(
        table, _model(), known=["price"], horizon=3, cutoffs=[origin]
    )
    single = _snapshot(
        table.assign(visits=0, weight=1, available_at=table["ds"]), origin
    )
    single = single.drop(columns=["visits", "weight", "available_at"])
    expected = forecast.backtest_staggered(
        single, _model(), known=["price"], horizon=3, cutoffs=[origin]
    )
    pd.testing.assert_frame_equal(result, expected)


def test_versions_need_different_publication_times() -> None:
    """Without a time nobody can tell which figure came first."""
    table = _table()
    row = table.iloc[[0]]
    name, date = row["unique_id"].iloc[0], row["ds"].iloc[0]
    twice = pd.concat([table, row.assign(y=0.0)], ignore_index=True)
    with pytest.raises(ValueError, match="same available_at") as error:
        forecast.backtest_staggered(twice, _model(), horizon=3)
    assert f"2 rows for {name} on {date}" in str(error.value)
    twice = pd.concat([table, row.assign(price=0.0)], ignore_index=True)
    with pytest.raises(ValueError, match="same known_at"):
        forecast.backtest_staggered(twice, _model(), known=["price"], horizon=3)
    undated = table[["unique_id", "ds", "y"]]
    with pytest.raises(ValueError, match="Keep one row per date"):
        forecast.backtest(undated, {"m": _model()}, horizon=3, windows=2)
    for known in ((), ("price",)):
        with pytest.raises(ValueError, match="Keep one row per date"):
            forecast.backtest_staggered(
                table.drop(columns="available_at"),
                _model(),
                known=known,
                horizon=3,
            )


def test_equal_rows_are_not_versions() -> None:
    """Two orders of one item on one day are a total of two, not one."""
    table = _table()[["unique_id", "ds", "y", "available_at"]]
    first, second = pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-06")
    past, later = table[table["ds"] < first], table[table["ds"] < second]
    past_twice, later_twice = pd.concat([past] * 2), pd.concat([later] * 2)
    model = _model()
    fitted = forecast.fit_delayed(past, model, origin=first, horizon=3)
    before = fitted.predict()
    options = dict(horizon=3, windows=2)
    for attempt in (
        lambda: forecast.run(past_twice, {"m": model}, **options),
        lambda: forecast.backtest_staggered(past_twice, model, **options),
        lambda: forecast.fit_delayed(
            past_twice, model, origin=first, horizon=3
        ),
        lambda: fitted.update(later_twice, origin=second),
    ):
        with pytest.raises(ValueError, match="Keep one row per date"):
            attempt()
    pd.testing.assert_frame_equal(fitted.predict(), before)
    # Rows that the fit already holds may come again with the new ones.
    fitted.update(later, origin=second)
    pd.testing.assert_frame_equal(
        fitted.predict(), _by_hand(_table(), model, second)
    )


def test_single_orders_are_not_taken_for_corrections() -> None:
    """Orders of one day belong together, although their times differ."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=60)
    orders = pd.DataFrame({"ds": days.repeat(4), "y": rng.uniform(1, 9, 240)})
    hours = pd.to_timedelta(rng.uniform(1, 20, 240), "h")
    orders["available_at"] = orders["ds"] + hours
    options = dict(horizon=3, windows=2)
    with pytest.warns(UserWarning, match="single orders, add them up"):
        forecast.backtest(orders, {"m": _model()}, **options)
    with pytest.warns(UserWarning, match="single orders, add them up"):
        forecast.backtest_staggered(orders, _model(), **options)
    # Without a word, five days with a second order would lose the first.
    few = orders.iloc[[*range(0, 240, 4), *range(1, 20, 4)]]
    with pytest.warns(UserWarning, match="On 5 of 60 dates") as caught:
        forecast.backtest(few, {"m": _model()}, **options)
    assert "series on 2025-01-01" in str(caught[0].message)
    total = forecast.clean_data(orders, combine="sum").data
    assert len(forecast.backtest(total, {"m": _model()}, **options)) == 6
    # For a quick correction the newest figure is the right one.
    hour = pd.Timedelta(1, "h")
    last = total.assign(available_at=total["ds"] + 9 * hour)
    quick = last[-20:].assign(y=0.0, available_at=last["ds"][-20:] + 8 * hour)
    with pytest.warns(UserWarning, match="Only the newest one counts"):
        result = forecast.backtest_staggered(
            pd.concat([last, quick]), _model(), **options
        )
    pd.testing.assert_frame_equal(
        result, forecast.backtest_staggered(last, _model(), **options)
    )
