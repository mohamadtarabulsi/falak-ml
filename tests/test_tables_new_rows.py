# SPDX-License-Identifier: SUL-1.0
"""New rows that write numbers and dates unlike the training table."""

import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _lineup

_LINEAR = {"linear": _lineup.models(False, "fast")["linear"]}


def _real(value):
    return value


def _point(value):
    return f"{value:.1f}"


def _comma(value):
    return f"{value:.1f}".replace(".", ",")


def _baskets(count=160):
    """Shipping costs depend on the basket, which varies as in shops."""
    rng = np.random.default_rng(1)
    basket = rng.lognormal(4, 1.1, count).round(1)
    cost = 5 + 0.1 * basket + rng.normal(0, 0.5, count)
    return basket, cost


def _learned(cells, answers):
    """Trains on one input."""
    model = tables.TablePredictor("Answer")
    return model.fit(
        pd.DataFrame({"Input": cells, "Answer": answers}), _LINEAR, n_jobs=1
    )


def _read(known, new):
    """Returns how new cells are read beside known ones."""
    frame = _columns.convert(pd.DataFrame({"it": known}))
    item = _columns.inspect(frame, {"it": "number"})[0]
    rows = _columns.convert(pd.DataFrame({"it": new}), known=[item])
    return _columns.read(item, rows["it"]).tolist()


@pytest.mark.parametrize("known", [_real, _point, _comma])
@pytest.mark.parametrize("new", [_point, _comma, lambda x: f"€ {_comma(x)}"])
def test_new_rows_show_their_own_decimal_sign(tmp_path, known, new):
    """The file with the new rows can come from another program."""
    basket, cost = _baskets()
    model = _learned([known(x) for x in basket[:150]], cost[:150])
    wanted = _learned(basket[:150], cost[:150]).predict(
        pd.DataFrame({"Input": basket[150:]})
    )
    assert (wanted - cost[150:]).abs().median() < 1
    model.save(tmp_path / "model.falak")
    again = tables.TablePredictor.load(tmp_path / "model.falak", trusted=True)
    rows = pd.DataFrame({"Input": [new(value) for value in basket[150:]]})
    # A single row has to do as well.
    alone = [again.predict(rows[i : i + 1]).item() for i in range(10)]
    np.testing.assert_allclose(again.predict(rows), wanted)
    np.testing.assert_allclose(alone, wanted)


@pytest.mark.parametrize(
    "known, new, wanted",
    [
        # Text that can be read in two ways follows the training rows.
        (["3,5", "2,25", "7,1"], ["1.019", "2.500"], [1019, 2500]),
        (["3,5", "2,25", "7,1"], ["1,019"], [1.019]),
        (["3.5", "2.25", "7.1"], ["1.019", "2.500"], [1.019, 2.5]),
        (["3.5", "2.25", "7.1"], ["1.019", "980"], [1.019, 980]),
        (["3.5 €", "2.25 €", "7.1 €"], ["1.019 €"], [1.019]),
        (["$3.50", "$1,225.00", "$7"], ["1,019"], [1019]),
        # Whole numbers don't show it, but a number below a thousand does.
        ([1250, 980, 2300], ["1.019", "980"], [1019, 980]),
        ([1250, 980, 2300], ["1,019", "980"], [1019, 980]),
        ([1250, 980, 2300], ["1.019"], [1.019]),
        # These have one meaning only.
        (
            [3.5, 2.25, 7],
            ["0,125", "1250,5", "1.019,00"],
            [0.125, 1250.5, 1019],
        ),
        (
            ["3,5", "2,25"],
            ["0.125", "1250.5", "1,019.00"],
            [0.125, 1250.5, 1019],
        ),
        (["3.5", "2.25"], ["1.250.000", "2.000"], [1250000, 2000]),
        (["3,5", "2,25"], ["1,250,000", "2,000"], [1250000, 2000]),
        # A slip in one of many cells changes nothing.
        (["$1,225.00", "$7.50"], [*["1,019"] * 60, "3,5"], [*[1019] * 60, 35]),
    ],
)
def test_only_clear_text_overrules_the_training_rows(known, new, wanted):
    assert _read(known, new) == wanted


@pytest.mark.parametrize(
    "known, new, wanted",
    [
        ([0.125, 0.3, 0.05], ["12,5 %", "7 %"], [0.125, 0.07]),
        ([0.125, 0.3, 0.05], ["12.5%"], [0.125]),
        (["0,125", "0,3"], ["12,5 %"], [0.125]),
        (["12,5 %", "30 %", "5 %"], [0.125, 0.07], [12.5, 7]),
        (["12,5 %", "30 %", "5 %"], ["0,125"], [12.5]),
        (["12%", "30%", "5%"], ["12,5 %"], [12.5]),
        # Signs on both sides or on none need no change, nor do small numbers.
        (["0.5%", "0.7%", "0.1%"], ["0.2%"], [0.2]),
        (["0.5%", "0.7%", "0.1%"], ["0.2"], [0.2]),
        (["12%", "30%", "5%"], ["12", "7.5"], [12, 7.5]),
        ([12.5, 30, 5], ["7.5%"], [7.5]),
        ([0.125, 0.3], [0.2, 0.1], [0.2, 0.1]),
    ],
)
def test_shares_and_percentages_are_the_same(known, new, wanted):
    np.testing.assert_allclose(_read(known, new), wanted)


def _dates(known, new):
    """Returns how new dates are read beside known ones."""
    item = _columns.inspect(pd.DataFrame({"it": known}), {"it": "date"})[0]
    return _columns.read(item, pd.Series(new)).dt.strftime("%m-%d").tolist()


_DAYS = pd.to_datetime(["2025-03-24", "2025-12-10", "2025-04-05"])


@pytest.mark.parametrize(
    "known",
    [
        _DAYS,
        _DAYS.strftime("%Y-%m-%d"),
        _DAYS.strftime("%m/%d/%Y"),
        _DAYS.strftime("%d.%m.%Y"),
    ],
    ids=["real", "ISO", "month first", "day first"],
)
@pytest.mark.parametrize(
    "new, wanted",
    [
        (["10.12.2025"], ["12-10"]),
        (["10/12/2025", "24/03/2025"], ["12-10", "03-24"]),
        (["12/10/2025", "03/24/2025"], ["12-10", "03-24"]),
        (["10-12-25 08:30", "24-03-25 09:00"], ["12-10", "03-24"]),
        (["2025-12-10"], ["12-10"]),
    ],
)
def test_new_dates_show_which_part_is_the_day(known, new, wanted):
    assert _dates(known, new) == wanted


def test_unclear_dates_follow_the_training_rows():
    new = ["10/12/2025", "05/04/2025"]
    assert _dates(_DAYS.strftime("%d/%m/%Y"), new) == ["12-10", "04-05"]
    assert _dates(_DAYS.strftime("%d.%m.%Y"), new) == ["12-10", "04-05"]
    assert _dates(_DAYS.strftime("%m/%d/%Y"), new) == ["10-12", "05-04"]
    assert _dates(_DAYS, new) == ["10-12", "05-04"]


@pytest.mark.parametrize(
    "known, new, said",
    [
        (
            pd.date_range("2025-01-01", periods=60),
            "10/12/2025",
            "10/12/2025 in Input was read as 12 October 2025. If the day "
            "comes first, write such dates like 2025-12-10",
        ),
        (
            np.arange(60) * 37 % 1250,
            "1.019",
            "The point in 1.019 in Input was read as a decimal point. If it "
            "separates thousands, remove it",
        ),
        (
            np.arange(60) / 60,
            "12,5 %",
            "Input has percent signs in one table only. 0.15 in the other "
            "counts as 15%",
        ),
        (
            ["north", "south", "west"] * 20,
            "nroth",
            "Input holds 'nroth' in the new row, which no training row had. "
            "Correct the spelling if it is wrong",
        ),
        (
            np.arange(60) * 37 % 1250,
            "ten",
            "Input holds 'ten' in the new row, which can't be read as a "
            "number, so it counts as blank",
        ),
        (["north", "south", "west"] * 20, "North", None),
        (["north", "south", "west"] * 20, None, None),
        (pd.date_range("2025-01-01", periods=60), "10/10/2025", None),
        (pd.date_range("2025-01-01", periods=60), "10.12.2025", None),
        (np.arange(60) * 37 % 1250, "1019", None),
        (np.arange(60) / 4, "1.019", None),
    ],
)
def test_a_warning_names_new_text_that_leaves_a_doubt(known, new, said):
    model = _learned(known, np.arange(60) * 1.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.DataFrame({"Input": [new]}))
    found = [str(entry.message) for entry in caught]
    assert found == ([f"Check the new rows. {said}"] if said else [])
    assert all(entry.filename == __file__ for entry in caught)


@pytest.mark.parametrize(
    ("places", "said"),
    [
        (["east", "east", "north"], "'east' in 2 of 3 new rows, which no"),
        (["east", "north", "south", None], None),
    ],
)
def test_a_few_new_words_are_no_mistake(places, said):
    model = _learned(["north", "south", "west"] * 20, np.arange(60) * 1.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.DataFrame({"Input": places}))
    found = [str(entry.message) for entry in caught]
    assert len(found) == bool(said) and all(said in text for text in found)


def test_a_new_word_among_very_many_is_no_mistake():
    """Models only keep the most common ones, so any other may be known."""
    known = [f"street {number % 400}" for number in range(1200)]
    model = _learned(known, np.arange(1200) % 7 * 1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.predict(pd.DataFrame({"Input": ["street 399", "road"]}))


_WAYS = [
    [True, False],
    ["TRUE", "FALSE"],
    [1, 0],
    [1.0, 0.0],
    ["1", "0"],
    ["yes", "no"],
    ["t", "f"],
    ["Y", "N"],
]


@pytest.mark.parametrize("known", [_WAYS[0], _WAYS[2], _WAYS[5]])
@pytest.mark.parametrize("new", _WAYS)
def test_yes_and_no_can_be_written_in_other_ways(known, new):
    """Python writes True, a database t or 1 and a person yes."""
    if known == [1, 0] and new[0] in ("yes", "t", "Y"):
        pytest.skip("such a word among numbers is unknown")
    rng = np.random.default_rng(0)
    promo = rng.integers(0, 2, 200)
    sales = 100 * promo + rng.normal(0, 30, 200)
    model = _learned([known[1 - x] for x in promo], sales)
    found = model.predict(pd.DataFrame({"Input": new}))
    assert np.allclose(found, [100, 0], atol=10)


def test_other_pairs_of_words_stay_apart():
    """Y and Z are no yes and no, so 1 is a new word."""
    levels = _encoding.Encoder((_columns.Column("it", "category"),))
    levels.fit(pd.DataFrame({"it": ["Y", "Z"] * 5}))
    found = levels.transform(pd.DataFrame({"it": ["y", "1", "yes"]}))["it"]
    assert found.tolist() == ["Y", "(other)", "(other)"]


@pytest.mark.parametrize("name", ["delivery month", "delivery days", "1"])
def test_a_column_named_like_a_part_of_another_counts(name):
    """The month taken from a date would replace the one of the user."""
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2025-01-01")
    table = pd.DataFrame(
        {
            name: rng.integers(1, 13, 200),
            "delivery": start + pd.to_timedelta(rng.integers(0, 300, 200), "D"),
            1: rng.random(200),
        }
    )
    usual = 10 * table[name]
    table["cost"] = usual + rng.normal(0, 10, 200)
    model = tables.TablePredictor("cost").fit(table[:150], _LINEAR, n_jobs=1)
    found = model.predict(table[150:].drop(columns="cost"))
    assert np.allclose(found, usual[150:], atol=12)
