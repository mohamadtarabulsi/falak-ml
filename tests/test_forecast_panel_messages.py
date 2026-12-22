# SPDX-License-Identifier: SUL-1.0
"""Checks that refused inputs name the column, series and date at fault."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")


def _data(count=30):
    dates = pd.date_range("2024-01-01", periods=count)
    step = np.arange(2 * count)
    return pd.DataFrame(
        {
            "unique_id": ["a"] * count + ["b"] * count,
            "ds": [*dates, *dates],
            "y": step % 7 + 1.0,
            "promo": step % 3 == 0,
            "price": step % 4 + 0.5,
            "known_at": "2023-12-01",
        }
    )


def _recipe():
    return forecast.neural("gru", context=5, block_size=2, epochs=1)


def test_a_static_column_that_changes():
    """The message names the column, the series and the first new value."""
    data = _data().assign(size=1.0, region="north")
    data.loc[41, "size"] = 2.0
    message = "constant.* size of b changes at 2024-01-12.* known, or as past"
    roles = {"static": ["size"], "categorical": ["region"]}
    with pytest.raises(ValueError, match=message):
        _recipe().fit(data, **roles)
    data = data.assign(size=1.0)
    data.loc[5:, "region"] = "south"
    with pytest.raises(ValueError, match="region of a changes at 2024-01-06"):
        _recipe().fit(data, **roles)


def test_a_forgotten_plan():
    """The message names the argument, the columns and the way out."""
    data = _data()
    model = _recipe().fit(data, known=["promo", "price"])
    with pytest.raises(ValueError) as error:
        model.predict(data, horizon=2)
    message = str(error.value)
    assert "Missing columns: ['price', 'promo']" in message
    assert "known=['price', 'promo'], so pass future=" in message
    assert "belongs in past" in message
    plan = model.future_frame(data, horizon=2).assign(promo=1)
    with pytest.raises(ValueError, match=r"Missing columns: \['price'\]"):
        model.predict(data, horizon=2, future=plan)


def test_a_history_shorter_than_the_context():
    """Every short series is named with its number of rows."""
    data = _data()
    model = _recipe().fit(data)
    short = data.drop(index=range(30, 57))
    exact = data.iloc[25:30].assign(unique_id="c")
    short = pd.concat([short, exact], ignore_index=True)
    message = "needs 5 periods.* short: b .3 rows.. Leave .*min_history"
    with pytest.raises(ValueError, match=message):
        model.predict(short, horizon=2)
    # Without the short series the same call works.
    assert len(model.predict(short[short["unique_id"] != "b"], horizon=2)) == 4
