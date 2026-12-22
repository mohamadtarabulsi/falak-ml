# SPDX-License-Identifier: SUL-1.0
"""Rows and series of a panel that a neural model trains on."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")

_DAY = pd.Timedelta(1, "D")


def _panel(short=5, starts=(0, 3)):
    """Two long stores and a new one, all with the same last date."""
    dates = pd.date_range("2024-01-01", periods=20)
    parts = [
        pd.DataFrame(
            {
                "unique_id": key,
                "ds": dates[first:],
                "y": np.arange(first, 20) % 7 + level,
                "kind": kind,
            }
        )
        for key, first, level, kind in (
            ("a", starts[0], 1.0, "school"),
            ("b", starts[1], 5.0, "office"),
            ("new", 20 - short, 9.0, "club"),
        )
    ]
    return pd.concat(parts, ignore_index=True)


def _long(data):
    return data[data["unique_id"] != "new"]


def _recipe(**kwargs):
    settings = {"context": 4, "block_size": 2, "hidden_size": 4, "epochs": 1}
    return forecast.neural("gru", **(settings | kwargs))


@pytest.mark.parametrize("starts", [(0, 0), (0, 3)])
def test_a_late_release_ends_training_for_every_start(starts):
    """Equal and unequal starts both stop before the unpublished day."""
    data = _long(_panel(starts=starts)).drop(columns="kind")
    late = data["ds"].ge("2024-01-18") & data["unique_id"].eq("a")
    released = data["ds"].where(~late, data["ds"].max() + _DAY)
    model = _recipe().fit(data.assign(available_at=released))
    before = _recipe().fit(data[data["ds"] < "2024-01-18"])
    assert model.training == before.training
    pd.testing.assert_frame_equal(
        model.predict(data, horizon=2), before.predict(data, horizon=2)
    )


@pytest.mark.parametrize("weight", [None, "cost"])
def test_a_short_series_is_left_out_and_still_gets_a_forecast(weight):
    """The weights equal those of a fit without the new store."""
    data = _panel().assign(cost=lambda rows: 1.0 + rows["ds"].dt.day % 3)
    with pytest.warns(UserWarning, match="Left out of training") as caught:
        model = _recipe().fit(data, sample_weight=weight)
    message = str(caught[0].message)
    assert "new (5 rows)" in message
    assert "needs 6 rows for context=4 and block_size=2" in message
    assert caught[0].filename == __file__
    alone = _recipe().fit(_long(data), sample_weight=weight)
    assert model.training == alone.training
    with pytest.warns(UserWarning, match="new .5 rows"):
        tuned = alone.fine_tune(data, sample_weight=weight)
    expected = alone.fine_tune(_long(data), sample_weight=weight)
    assert tuned.training == expected.training
    history = data.drop(columns="cost")
    result = model.predict(history, horizon=3)
    assert result["unique_id"].tolist() == ["a"] * 3 + ["b"] * 3 + ["new"] * 3
    pd.testing.assert_frame_equal(result, alone.predict(history, horizon=3))


def test_a_label_of_a_series_left_out_stays_unknown():
    """No input column stands for a category without training rows."""
    data = _panel()
    with pytest.warns(UserWarning, match="Left out of training"):
        model = _recipe().fit(data, categorical=["kind"])
    assert model.fields.vocabulary == (("kind", ("office", "school")),)
    assert len(model.predict(_long(data), horizon=2)) == 4
    with pytest.raises(ValueError, match="unknown category"):
        model.predict(data, horizon=2)


def test_held_out_blocks_count_for_the_minimum():
    """Validation takes its last rows before windows are formed."""
    data = _panel(short=9)
    recipe = _recipe(validation_windows=2)
    with pytest.warns(UserWarning, match="new .9 rows.*needs 10 rows"):
        model = recipe.fit(data)
    assert model.training == recipe.fit(_long(data)).training
    # One row more fills a window, so no warning and different weights.
    longer = recipe.fit(_panel(short=10))
    assert longer.training != model.training


def test_separate_validation_rows_leave_the_same_series_out():
    """Neither the labels nor the validation score contain the new store."""
    data = _panel(short=9)
    recipe = _recipe(validation_windows=2)
    train = data["ds"] < "2024-01-17"
    tables = {"validation_data": data[~train], "categorical": ["kind"]}
    with pytest.warns(UserWarning, match="new .5 rows"):
        model = recipe.fit(data[train], **tables)
    tables["validation_data"] = _long(tables["validation_data"])
    alone = recipe.fit(_long(data[train]), **tables)
    assert model.training == alone.training
    assert model.fields == alone.fields


def test_no_series_with_a_training_window():
    """The message names the closest series and the settings at fault."""
    data = _panel(short=5).groupby("unique_id").tail(5)
    data = data[(data["unique_id"] != "a") | (data["ds"] > "2024-01-16")]
    message = (
        "at least 7 periods per series for context=4 and block_size=2, plus "
        "output_chunk_shift=1. The longest series, b, has 5"
    )
    with pytest.raises(ValueError, match=message):
        _recipe(output_chunk_shift=1).fit(data)


def test_validation_with_different_ends_says_how_to_continue():
    """The advice in the message works as written."""
    data = _long(_panel())
    data = data[(data["unique_id"] == "a") | (data["ds"] < "2024-01-18")]
    recipe = _recipe(validation_windows=1)
    with pytest.raises(ValueError) as error:
        recipe.fit(data)
    message = str(error.value)
    assert "b ends at 2024-01-17" in message
    assert "a at 2024-01-20" in message
    assert "rows up to 2024-01-17" in message
    assert "leave out those that end early" in message
    model = recipe.fit(data[data["ds"] <= "2024-01-17"])
    result = model.predict(data, horizon=2)
    assert result["ds"].min() == pd.Timestamp("2024-01-21")
    with pytest.raises(ValueError, match="b ends at 2024-01-17"):
        forecast.predict_staggered(data, recipe, horizon=2)


def test_separate_validation_rows_start_the_next_day():
    """The message names the series and both dates."""
    data = _long(_panel())
    tables = [data[data["ds"] < "2024-01-18"], data[data["ds"] > "2024-01-18"]]
    with pytest.raises(ValueError, match="a starts at 2024-01-19.* 2024-01-18"):
        _recipe(validation_windows=1).fit(tables[0], validation_data=tables[1])


def test_late_inputs_name_the_row():
    """A row that is out only after the forecast starts is refused."""
    data = _long(_panel()).assign(promo=0, known_at="2023-12-01")
    model = _recipe().fit(data, known=["promo"])
    late = data["unique_id"].eq("b") & data["ds"].eq("2024-01-15")
    for column in ("available_at", "known_at"):
        stamps = data["ds"].where(~late, pd.Timestamp("2024-01-21"))
        message = f"row of b for 2024-01-15.* has {column} 2024-01-21"
        with pytest.raises(ValueError, match=message):
            model.future_frame(data.assign(**{column: stamps}), horizon=2)
