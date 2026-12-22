# SPDX-License-Identifier: SUL-1.0
"""Saved settings that meet another table or another question."""

import dataclasses

import numpy as np
import pytest

from falak_ml.forecast import advanced, auto
from tests import assistant_work as work


@pytest.fixture(name="settings", scope="module")
def fixture_settings():
    """The settings of a forecast for a week, with a planned price."""
    data = work.sales(120).assign(Price=np.tile(np.arange(120) % 3, 2))
    result = auto(data, 7, target="Sales", pretrained=False, change=work.QUICK)
    return dataclasses.replace(result.settings, known=[], past=["Price"])


@pytest.mark.parametrize(
    ("names", "lost"),
    [
        ({"Date": "Day"}, ["'Date' (date)"]),
        ({"Store": "Shop"}, ["'Store' (series)"]),
        ({"Price": "Cost"}, ["'Price' (past)"]),
        (
            {"Date": "Day", "Sales": "Turnover"},
            ["'Date' (date)", "'Sales' (target)"],
        ),
    ],
)
def test_columns_with_new_names_are_named(settings, names, lost):
    data = work.sales(120).assign(Price=1.0).rename(columns=names)
    with pytest.raises(ValueError) as caught:
        advanced(data, settings, progress=False)
    text = str(caught.value)
    names = ", ".join(lost)
    assert text.startswith(f"The table has no column {names}. ")
    assert str(list(data)) in text
