# SPDX-License-Identifier: SUL-1.0
"""Known rows and rows to predict that come from different programs."""

import numpy as np
import pandas as pd
import pytest

from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


def _run(folder, known, new):
    """Learns the column Cost from an Excel file and predicts CSV rows."""
    pytest.importorskip("openpyxl")
    known.to_excel(folder / "known.xlsx", index=False)
    new.to_csv(folder / "new.csv", index=False, sep=";")
    return prediction_work.learn(
        folder / "known.xlsx", "Cost", new_rows=str(folder / "new.csv")
    )


def _comma(value):
    return f"{value:.1f}".replace(".", ",")


@pytest.mark.parametrize("share", [False, True], ids=["number", "percent"])
def test_a_german_file_after_one_from_excel(tmp_path, share):
    rng = np.random.default_rng(1)
    size = rng.uniform(1, 60, 130).round(1)
    cost = 5 + 3 * size + rng.normal(0, 15, 130)
    given = size / 100 if share else size
    new = [_comma(x) + " %" * share for x in size[100:]]
    found = _run(
        tmp_path,
        pd.DataFrame({"Size": given, "Kind": 1, "Cost": cost})[:100],
        pd.DataFrame({"Size": new, "Kind": 1}),
    )
    guess = prediction_work.saved(found)["predicted Cost"]
    assert (guess - cost[100:]).abs().mean() < 20
    assert not prediction_work.checks(found)
    assert ("percent signs" in prediction_work.notes(found)) == share


@pytest.mark.parametrize(
    "known, named",
    [
        (np.arange(100) * 37 % 1250, True),
        (np.arange(100) * 37 % 1250 / 8, True),
        ([f"{x / 8} t" for x in range(100)], False),
    ],
    ids=["whole", "fractions", "text"],
)
def test_a_point_that_nothing_explains_is_pointed_out(tmp_path, known, named):
    """Text with other decimals shows what the point means, but Excel can't."""
    frame = pd.DataFrame({"Load": known, "Cost": np.arange(100) * 1.5})
    found = _run(tmp_path, frame, pd.DataFrame({"Load": ["1.019", "1.203"]}))
    assert prediction_work.checks(found) == (
        "- The point in numbers such as 1.019 in Load was read as a decimal "
        "point. If it separates thousands, remove it"
        if named
        else ""
    )
