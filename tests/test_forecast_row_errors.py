# SPDX-License-Identifier: SUL-1.0
"""Wrong future rows are reported by series, date and next step."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _row_errors

_FIRST = pd.Timestamp("2025-02-10")
_DAY = pd.Timedelta(1, "D")


def _data():
    """Returns four stores with a promotion plan known before the origin."""
    dates = pd.date_range("2025-01-01", periods=43)
    promo = np.arange(172) % 5 == 0
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(["01", "02", "03", "04"], 43),
            "ds": np.tile(dates, 4),
            "y": np.arange(172) % 7 + 10.0 * promo,
            "promo": promo.astype(float),
            "known_at": pd.Timestamp("2024-12-01"),
        }
    )
    past = frame["ds"] < _FIRST
    plan = frame[~past].drop(columns="y").reset_index(drop=True)
    return frame[past].reset_index(drop=True), plan


def _at(plan, key, day=0):
    """Selects one row of the plan."""
    return (plan["unique_id"] == key) & (plan["ds"] == _FIRST + day * _DAY)


def _wrong(plan):
    """Maps each mistake to its rows and what the message has to say."""
    yes = plan["promo"].astype(object).mask(_at(plan, "02", 1), "yes")
    return {
        "missing": (
            plan[~_at(plan, "03", 1)],
            ["No row for 03 on 2025-02-11."],
        ),
        "missing store": (
            plan[plan["unique_id"] != "03"],
            ["No row for 03 on 2025-02-10 to 2025-02-12 (3 rows)."],
        ),
        "duplicate": (
            pd.concat([plan, plan[_at(plan, "02", 2)]]),
            ["More than one row for 02 on 2025-02-12."],
        ),
        "extra date": (
            pd.concat(
                [plan, plan[_at(plan, "04", 2)].assign(ds=_FIRST - _DAY)]
            ),
            [
                "Not a forecast date: 04 on 2025-02-09.",
                "The forecast runs from 2025-02-10 to 2025-02-12.",
            ],
        ),
        "extra store": (
            pd.concat([plan, plan[_at(plan, "04")].assign(unique_id="9")]),
            [
                "No forecast for series 9.",
                "covers series 01, 02, 03 and 1 more",
            ],
        ),
        "lost zeros": (
            plan.assign(unique_id=plan["unique_id"].astype(int)),
            ["Is 1 meant to be 01?", 'dtype={"unique_id": str}'],
        ),
        "one day late": (
            plan.assign(ds=plan["ds"] + _DAY),
            [
                "Every ds of 01, 02, 03 and 1 more is 1 day later than needed.",
                "01 starts on 2025-02-11, but its first forecast date is "
                "2025-02-10.",
            ],
        ),
        "time zone": (
            plan.assign(ds=plan["ds"].dt.tz_localize("America/Chicago")),
            [
                "Every ds of 01, 02, 03 and 1 more is 6 hours later than "
                "needed.",
                "ds.dt.tz_localize(None)",
            ],
        ),
        "blank": (
            plan.assign(promo=plan["promo"].mask(_at(plan, "02", 1))),
            ["for 02 on 2025-02-11"],
        ),
        "text": (
            plan.assign(promo=yes),
            ["for 02 on 2025-02-11", "'yes'"],
        ),
        "no release": (
            plan.assign(known_at=plan["known_at"].mask(_at(plan, "04"))),
            ["known_at", "for 04 on 2025-02-10"],
        ),
        "late": (
            plan.assign(
                known_at=plan["known_at"].mask(_at(plan, "04", 1), _FIRST)
            ),
            [
                "known_at must be strictly before origin.",
                "04 on 2025-02-11 has known_at 2025-02-10, but its forecast "
                "starts on 2025-02-10.",
            ],
        ),
    }


_CASES = list(_wrong(_data()[1]))


def _attempts(history):
    """Lists every way to pass a separate plan in pandas."""
    known = ["promo"]
    template = forecast.Predictor(3, known=known)
    fitted = forecast.fit_regression(history, horizon=3, known=known)
    direct = forecast.regression(strategy="direct")
    by_lead = forecast.fit_regression(
        history, direct, horizon=3, known=known, known_by_horizon={3: []}
    )
    predictor = template.fit_single(history, forecast.regression())
    staggered = forecast.StaggeredPredictor(template).fit_single(
        history, forecast.regression()
    )
    return {
        "fit_regression": lambda rows: fitted.predict(future=rows),
        "known_by_horizon": lambda rows: by_lead.predict(future=rows),
        "Predictor": predictor.predict,
        "predict_panel": lambda rows: predictor.predict_panel(history, rows),
        "StaggeredPredictor": staggered.predict,
        "predict_staggered": lambda rows: forecast.predict_staggered(
            history, horizon=3, known=known, future=rows
        ),
    }


@pytest.fixture(name="attempts", scope="module")
def _fixture():
    return _attempts(_data()[0])


@pytest.mark.parametrize("case", _CASES)
def test_pandas_messages(attempts, case):
    """Every entry point names the rows of a wrong plan."""
    rows, parts = _wrong(_data()[1])[case]
    for name, attempt in attempts.items():
        with pytest.raises(ValueError) as caught:
            attempt(rows)
        for part in parts:
            assert part in str(caught.value), (name, str(caught.value))


@pytest.mark.parametrize("case", _CASES)
def test_missing_future_messages(case):
    """The check before training explains the same mistakes."""
    history, plan = _data()
    rows, parts = _wrong(plan)[case]
    options = {"horizon": 3, "known": ["promo"]}
    if case == "one day late":
        # Rows after the forecast don't count, which leaves the first date.
        keys = forecast.missing_future(history, rows, **options)
        assert keys["unique_id"].tolist() == ["01", "02", "03", "04"]
        assert keys["ds"].eq(_FIRST).all()
        return
    if case in ("missing", "missing store", "blank", "no release"):
        keys = forecast.missing_future(history, rows, **options)
        assert _row_errors.rows(keys) in parts[-1].replace(".", " ")
        return
    with pytest.raises(ValueError) as caught:
        forecast.missing_future(history, rows, **options)
    for part in parts:
        assert part in str(caught.value)


@pytest.mark.parametrize("case", _CASES)
def test_polars_messages(case):
    """Polars forecasts explain a wrong plan in the same words."""
    pl = pytest.importorskip("polars")
    history, plan = _data()
    fitted = forecast.fit_polars(
        pl.from_pandas(history), horizon=3, known=("promo",)
    )
    rows, parts = _wrong(plan)[case]
    if case == "text":
        rows = rows.assign(promo=rows["promo"].astype(str))
    with pytest.raises(ValueError) as caught:
        fitted.predict(pl.from_pandas(rows))
    for part in parts:
        assert part in str(caught.value)


def _embedded(rows):
    """Compares models on one table with blank future targets."""
    history, _ = _data()
    return forecast.run(
        pd.concat([history, rows], ignore_index=True),
        {"ridge": forecast.regression()},
        horizon=3,
        windows=2,
        known=["promo"],
        level=None,
        select=False,
        ensemble=False,
    )


def _polars_embedded(rows):
    history, _ = _data()
    return forecast.polars_run(
        pytest.importorskip("polars").from_pandas(
            pd.concat([history, rows], ignore_index=True)
        ),
        horizon=3,
        windows=2,
        known=("promo",),
    )


@pytest.mark.parametrize("run", [_embedded, _polars_embedded])
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda p: p[~_at(p, "03", 1)], "No row for 03 on 2025-02-11"),
        (
            lambda p: pd.concat([p, p[_at(p, "02", 2)]]),
            "02 on 2025-02-12",
        ),
        (
            lambda p: p.assign(ds=p["ds"] + _DAY),
            "Expected 2025-02-10 after 2025-02-09, not 2025-02-11",
        ),
        (
            lambda p: p.assign(ds=p["ds"] + pd.Timedelta(5, "h")),
            "not 2025-02-10 05:00:00. Dates with a time zone count in UTC",
        ),
        (
            lambda p: p.assign(promo=p["promo"].mask(_at(p, "02", 1))),
            "for 02 on 2025-02-11",
        ),
        (
            lambda p: p.assign(known_at=p["ds"]),
            "01 on 2025-02-10 has known_at 2025-02-10, but its forecast "
            "starts on 2025-02-10",
        ),
    ],
)
def test_embedded_plan(run, change, expected):
    """A plan inside the table gets the same detail."""
    _, plan = _data()
    with pytest.raises(ValueError) as caught:
        run(change(plan))
    assert expected in str(caught.value)


def test_embedded_plan_is_too_short():
    """One table with too few planned days says how many it needs."""
    _, plan = _data()
    with pytest.raises(ValueError, match="needs rows until 2025-02-12, and"):
        _embedded(plan[plan["ds"] < _FIRST + 2 * _DAY])


def test_partly_observed_table():
    """A blank target before the end of history is found by date."""
    history, _ = _data()
    history.loc[_at(history, "02", -3), "y"] = np.nan
    with pytest.raises(ValueError, match="No y for 02 on 2025-02-07, while"):
        forecast.prepare(history)
    history["y"] = np.nan
    with pytest.raises(ValueError, match="Every y is empty"):
        forecast.prepare(history)


def test_unequal_starts_and_wrong_frequency():
    """Gaps are counted from each series' own first date."""
    history, _ = _data()
    late = history[
        (history["unique_id"] != "02") | (history["ds"] > "2025-01-20")
    ]
    forecast.prepare(late, allow_unequal_starts=True)
    with pytest.raises(ValueError, match="No row for 02 on 2025-01-01 to"):
        forecast.prepare(late)
    with pytest.raises(ValueError, match="No row for 02 on 2025-01-25"):
        forecast.prepare(
            late[late["ds"].ne("2025-01-25") | late["unique_id"].ne("02")],
            allow_unequal_starts=True,
        )
    with pytest.raises(ValueError, match="repeat with freq D"):
        forecast.prepare(history, freq="h")


def test_integer_periods():
    """Integer dates are reported as periods."""
    pl = pytest.importorskip("polars")
    history = pl.DataFrame(
        {
            "ds": range(30),
            "y": [float(i % 4) for i in range(30)],
            "promo": [i % 2 for i in range(30)],
            "known_at": [-1] * 30,
        }
    )
    fitted = forecast.fit_polars(history, horizon=3, freq=1, known=("promo",))
    plan = pl.DataFrame(
        {"ds": [32, 33, 34], "promo": [0] * 3, "known_at": [-1] * 3}
    )
    with pytest.raises(ValueError, match="2 periods later than needed. series"):
        fitted.predict(plan)
    with pytest.raises(ValueError, match="for series on 30 and 31"):
        fitted.predict(plan.head(1))


def test_boolean_and_identifier_hints():
    """Common column types come with the conversion that fixes them."""
    history, plan = _data()
    with pytest.raises(ValueError, match="Turn True and False into 1 and 0"):
        forecast.fit_regression(
            history.assign(y=history["y"] > 0), horizon=3, known=["promo"]
        )
    mixed = pd.concat([history, plan.assign(unique_id=1)])
    with pytest.raises(ValueError, match=r"with astype\(str\)"):
        forecast.prepare(mixed)
    history.loc[3, "unique_id"] = None
    with pytest.raises(ValueError, match="Rows without unique_id: 1"):
        forecast.prepare(history)


def test_long_lists_are_counted():
    """Messages stay short for plans of many series."""
    grid = pd.MultiIndex.from_product(
        [[f"s{i:03d}" for i in range(500)], pd.date_range("2025", periods=30)],
        names=["unique_id", "ds"],
    ).to_frame(index=False)
    message = str(_row_errors.mismatch(grid.iloc[45:], grid))
    assert "s000 on 2025-01-01 to 2025-01-30 (30 rows)" in message
    assert "s001 on 2025-01-01 to 2025-01-15 (15 rows)" in message
    message = str(_row_errors.mismatch(grid[grid["ds"] > "2025-01-02"], grid))
    assert "s002 on 2025-01-01 and 2025-01-02, 497 more series." in message
    assert len(message) < 300


def test_series_with_different_ends():
    """The range of dates belongs to the named series."""
    history, plan = _data()
    history = history[~_at(history, "02", -1)]
    early = plan[_at(plan, "02", 0)].assign(ds=pd.Timestamp("2025-02-08"))
    plan = pd.concat([plan, early])
    options = {"horizon": 3, "known": ["promo"]}
    with pytest.raises(ValueError) as caught:
        forecast.predict_staggered(history, future=plan, **options)
    assert str(caught.value) == (
        "Expected exactly one row per future ID and date. Not a forecast "
        "date: 02 on 2025-02-08. The forecast of 02 runs from 2025-02-09 to "
        "2025-02-11. No row for 02 on 2025-02-09. forecast.future_frame "
        "returns exactly the rows needed."
    )


def test_shift_names_its_series():
    """A plan that is only late for one issue date blames no other series."""
    history, plan = _data()
    history = history[~_at(history, "02", -1)]
    template = forecast.Predictor(3, known=["promo"])
    model = forecast.StaggeredPredictor(template).fit_single(
        history, forecast.regression()
    )
    with pytest.raises(ValueError, match="Every ds of 02 is 1 day later"):
        model.predict(plan)


def test_unknown_series_without_dates():
    """A plan with two mistakes still names a missing column."""
    history, plan = _data()
    options = {"horizon": 3, "known": ["promo"]}
    wrong = plan.drop(columns="ds").assign(unique_id="9")
    staggered = forecast.StaggeredPredictor(forecast.Predictor(**options))
    staggered.fit_single(history, forecast.regression())
    history["available_at"] = history["ds"]
    delayed = forecast.fit_delayed(history, origin=_FIRST, **options)
    for model in (staggered, delayed):
        with pytest.raises(ValueError, match=r"Missing columns: \['ds'\]"):
            model.predict(future=wrong)


def test_empty_plan():
    """An empty table lists what every engine needs."""
    pl = pytest.importorskip("polars")
    history, plan = _data()
    options = {"horizon": 3, "known": ["promo"]}
    model = forecast.fit_regression(history, **options)
    table = forecast.fit_polars(pl.from_pandas(history), **options)
    for predict, rows in (
        (lambda rows: model.predict(future=rows), plan.head(0)),
        (table.predict, pl.from_pandas(plan.head(0))),
    ):
        with pytest.raises(ValueError, match=r"No row for 01 on 2025-02-10"):
            predict(rows)


@pytest.mark.parametrize(
    "call",
    [
        lambda data: forecast.prepare(data, freq="D"),
        lambda data: forecast.future_frame(data, 3),
        lambda data: forecast.fit_regression(data, horizon=3),
        lambda data: forecast.predict_staggered(
            data, forecast.regression(), horizon=3
        ),
        lambda data: forecast.fit_delayed(data, horizon=3, origin=_FIRST),
        lambda data: forecast.Predictor(3).fit(
            data, {"model": forecast.regression()}, windows=2
        ),
    ],
)
def test_wrong_release_times_are_located(call):
    """One bad time among many rows can be found from the message."""
    history = _data()[0].assign(available_at=lambda rows: rows["ds"])
    times = history["available_at"].astype(object)
    row = _at(history, "03", -5)
    for time, words in (
        (None, "Missing or unreadable for 03 on 2025-02-05"),
        ("soon", "for 03 on 2025-02-05, such as 'soon'"),
        ("2025-02-04", "03 .*2025-02-05"),
    ):
        with pytest.raises(ValueError, match=f"available_at.*{words}"):
            call(history.assign(available_at=times.mask(row, time)))


@pytest.mark.parametrize(
    ("known", "words"),
    [
        (["y"], "'y' is a reserved name"),
        (["known_at"], "'known_at' is a reserved name"),
        (["promo", "promo"], "'promo' appears twice"),
        (["promo", 3], r"not \['promo', 3\]"),
    ],
)
def test_wrong_input_names_are_quoted(known, words):
    """The message says which entry of known is at fault, and why."""
    history, plan = _data()
    with pytest.raises(ValueError, match=f"distinct covariate names.*{words}"):
        forecast.fit_regression(history, horizon=3, known=known)
    with pytest.raises(ValueError, match=f"distinct covariate names.*{words}"):
        forecast.missing_future(history, plan, horizon=3, known=known)


def test_dates_in_another_format_lead_to_clean_data():
    """The message quotes the date and names the function that reads it."""
    history = _data()[0]
    words = history["ds"].dt.strftime("%d/%m/%Y")
    with pytest.raises(ValueError, match="'01/01/2025'. forecast.clean_data"):
        forecast.fit_regression(history.assign(ds=words), horizon=3)
    data = forecast.clean_data(history[["unique_id", "y"]].assign(ds=words))
    assert (data.data["ds"] == history["ds"]).all()
