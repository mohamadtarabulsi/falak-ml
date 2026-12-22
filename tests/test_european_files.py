# SPDX-License-Identifier: SUL-1.0
"""Checks files that write 25/04/2025 and 1.234,50."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import checks
from falak_ml import effects
from falak_ml import survival
from falak_ml import tables
from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns

_LINEAR = {"linear": linear_model.LinearRegression()}


def _comma(number: float) -> str:
    """Writes 1234.5 as 1.234,50."""
    swap = {",": ".", ".": ","}
    return "".join(swap.get(sign, sign) for sign in f"{number:,.2f}")


def _homes(count: int = 300) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the same homes in plain and in European writing."""
    rng = np.random.default_rng(0)
    days = rng.integers(0, 700, count)
    sold = pd.Timestamp("2024-01-01") + pd.to_timedelta(days, unit="D")
    size = rng.uniform(20, 200, count).round(1)
    price = (900 + 10 * size + 2 * days + rng.normal(0, 30, count)).round(2)
    plain = pd.DataFrame({"size": size, "sold": sold, "price": price})
    written = pd.DataFrame(
        {
            "size": [_comma(number) for number in size],
            "sold": sold.strftime("%d/%m/%Y"),
            "price": [f"{_comma(number)} €" for number in price],
        }
    )
    return plain, written


@pytest.mark.parametrize(
    "dates, wanted",
    [
        (["05/04/2025", "25/04/2025"], True),
        (["05/04/2025", "04/25/2025"], False),
        ([f"01/{m:02}/{y}" for y in (2024, 2025) for m in range(1, 13)], True),
        (["01/06/2025", "01/13/2025", None], False),
        (["05/04/2025"], False),
        (["5.4.25 10:30", None], True),
        (["25-04-2025", "2025-04-26"], True),
        (["2025-04-05", "April 6, 2025"], False),
        (["12.5", "10.4.3.1"], False),
    ],
)
def test_one_clear_date_settles_the_whole_column(dates, wanted):
    assert _messy_text.day_first(pd.Series(dates)) == wanted


@pytest.mark.parametrize(
    "numbers, wanted, first",
    [
        (["3,5", "12,25"], True, 3.5),
        (["1.234,50 €", "7", None], True, 1234.5),
        (["10.000", "10.500", "1.234,50"], True, 10_000),
        (["10.000", "850"], True, 10_000),
        (["3.0", "4.0"], False, 3),
        (["1,250", "2,500"], False, 1250),
        (["1.250", "2.500"], False, 1.25),
        (["1.250", "850", "?"], True, 1250),
        (["-1.250", "(850)"], True, -1250),
        (["1.250 €", "2.500 €"], True, 1250),
        (["€1.459", "€1.500"], False, 1.459),
        (["1.125", "3", "12"], False, 1.125),
        (["1.250", "850.5"], False, 1.25),
        (["(1,250.50)", "n/a"], False, -1250.5),
    ],
)
def test_the_column_shows_which_sign_marks_decimals(numbers, wanted, first):
    values = pd.Series(numbers)
    assert _messy_text.decimal_comma(values) == wanted
    assert _columns.read_numbers(values).iloc[0] == first


def test_round_thousands_keep_their_zeros():
    """Points with only zeros behind them look like 3.0."""
    given = pd.DataFrame(
        {"paid": ["10.000", "850", "2.000"], "id": ["3.0"] * 3}
    )
    found = _columns.convert(given)
    assert found["paid"].tolist() == given["paid"].tolist()
    assert found["id"].tolist() == [3, 3, 3]
    assert _columns.convert(given, ["paid"])["paid"].tolist() == [1e4, 850, 2e3]


def test_points_between_thousands_are_named():
    """One typing error in a long column changes nothing."""
    count = np.arange(500, 1500, 5)
    text = pd.Series([f"{number:,}".replace(",", ".") for number in count])
    text[7] = "soon"
    found, words, note = _messy_text.numbers(text.rename("Sold"))
    assert found.drop(7).tolist() == np.delete(count, 7).tolist()
    assert words.nonzero()[0].tolist() == [7]
    assert note == "Read Sold with points between thousands, as in 1.250"


def _bought() -> pd.DataFrame:
    """Customers whose size is written like 1.250, with an answer for each."""
    size = np.arange(500, 1500, 5)
    text = [f"{number:,}".replace(",", ".") for number in size]
    code = np.arange(200)
    return pd.DataFrame(
        {
            "size": text,
            "price": (3.0 + code % 2) * size,
            "mailed": code % 2,
            "gone": code % 3 > 0,
            "days": 2000.0 - size + code % 7,
        }
    )


@pytest.mark.parametrize(
    "build",
    [
        lambda data: (
            tables.TablePredictor("price")
            .fit(data[["size", "price"]], _LINEAR, n_jobs=1)
            .predict
        ),
        lambda data: (
            survival.SurvivalPredictor("days", "gone")
            .fit(data[["size", "days", "gone"]], ["cox"], n_jobs=1)
            .predict_chances
        ),
        lambda data: (
            effects.UpliftPredictor("mailed", "price")
            .fit(data[["size", "price", "mailed"]], n_jobs=1)
            .predict
        ),
    ],
    ids=["tables", "survival", "uplift"],
)
def test_a_new_row_is_read_like_the_training_rows(build):
    """Alone, 1.250 looks like one and a quarter."""
    predict = build(_bought())
    first, same, small = (
        predict(pd.DataFrame({"size": [size]})).to_numpy()
        for size in ("1.250", 1250, "505")
    )
    np.testing.assert_allclose(first, same)
    assert not np.allclose(first, small, rtol=0.05)


def test_tables_give_the_same_predictions_for_both_ways_of_writing():
    """A new row alone can't show which way it was written."""
    plain, written = _homes()
    models = [
        tables.TablePredictor("price").fit(data, _LINEAR, n_jobs=1)
        for data in (plain, written)
    ]
    boards = [model.leaderboard().drop(columns="seconds") for model in models]
    pd.testing.assert_frame_equal(*boards)
    assert boards[0]["rmse"].iat[0] < 35
    new = pd.DataFrame({"size": [101.5], "sold": [pd.Timestamp("2025-04-05")]})
    row = pd.DataFrame({"size": ["101,5"], "sold": ["05/04/2025"]})
    np.testing.assert_allclose(
        models[1].predict(row), models[0].predict(new), rtol=1e-9
    )
    notes = models[1].columns().set_index("name")["note"]
    assert "a comma is the decimal sign" in notes["size"]
    assert "the day comes before the month" in notes["sold"]


def test_time_to_event_counts_the_same_days():
    """The end column alone looks as if the month came first."""
    starts = pd.date_range("2024-01-01", periods=240)
    rng = np.random.default_rng(1)
    ends = pd.Series(starts + pd.to_timedelta(rng.integers(5, 300, 240), "D"))
    ends = ends.where((ends.dt.day <= 12) & (rng.random(240) < 0.9))
    data = pd.DataFrame({"start": starts, "end": ends, "size": rng.random(240)})
    written = data.assign(
        start=data["start"].dt.strftime("%d/%m/%Y"),
        end=data["end"].dt.strftime("%d/%m/%Y"),
    )
    models = [
        survival.SurvivalPredictor(start="start", end="end", as_of="2025-01-01")
        for _ in range(2)
    ]
    for model, frame in zip(models, (data, written)):
        model.fit(frame, ["cox"], n_jobs=1)
    np.testing.assert_allclose(
        *(model.predict_chances(data.head(3), [60, 120]) for model in models)
    )
    # On its own, this date could also be the 8th of May.
    rows = [data.iloc[[217]], written.iloc[[217]]]
    assert rows[1]["start"].item() == "05/08/2024"
    np.testing.assert_allclose(
        *(
            model.remaining(row.assign(end=None), [60])
            for model, row in zip(models, rows)
        )
    )


def test_a_check_of_a_model_orders_the_dates_correctly():
    """The training rows end before the test rows start."""
    plain, written = _homes()
    order = np.argsort(plain["sold"].to_numpy(), kind="stable")
    plain, written = plain.iloc[order], written.iloc[order]
    model = tables.TablePredictor("price").fit(plain, _LINEAR, n_jobs=1)
    last = plain["sold"].iloc[199]
    later = (plain["sold"] > last).to_numpy()
    result = checks.check_model(
        model,
        written[later].assign(size=plain["size"], price=plain["price"]),
        target="price",
        training=written[~later].assign(
            size=plain["size"], price=plain["price"]
        ),
        time="sold",
        checks=["seen"],
    )
    assert result.table["status"].tolist() == ["pass"]
