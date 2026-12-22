# SPDX-License-Identifier: SUL-1.0
"""Rows to predict that differ from the rows with an answer."""

import numpy as np
import pandas as pd
import pytest

from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


def _deliveries(count=200):
    """The days on the road are known once a delivery has arrived."""
    rng = np.random.default_rng(3)
    distance = rng.normal(300, 80, count).round()
    days = (distance / 100 + rng.normal(0, 1.2, count)).round(1)
    late = np.where(days + rng.normal(0, 0.5, count) > 3.2, "yes", "no")
    frame = pd.DataFrame({"Distance": distance, "Days": days, "Late": late})
    frame.loc[160:, "Late"] = ""
    return frame


def _checks(found):
    """Returns the part of the report that asks the user to check something."""
    _, _, text = found["from_file"]["report"].partition("Please check:\n")
    return text.partition("\n\n")[0]


def test_an_input_known_only_later_is_named(tmp_path):
    frame = _deliveries()
    frame["Days"] = frame["Days"].astype(object).where(frame.index < 160, "n/a")
    found = prediction_work.predict(tmp_path, frame, "Late")
    assert _checks(found) == (
        "- Days is blank in all 40 rows to predict, but filled in most rows "
        "with an answer. The score is too good for them. Run again with Days "
        "in ignore"
    )
    found = prediction_work.predict(tmp_path, frame, "Late", ignore=["Days"])
    assert not _checks(found)
    # A few gaps on both sides are nothing special.
    frame["Days"] = _deliveries()["Days"].mask(frame.index % 4 == 1)
    assert not _checks(prediction_work.predict(tmp_path, frame, "Late"))
    frame.loc[161:, "Days"] = np.nan
    found = prediction_work.predict(tmp_path, frame, "Late")
    assert "Days is blank in 39 of 40 rows to predict" in _checks(found)
    # One gap can be chance if other rows have gaps as well.
    frame.loc[161:, "Late"] = "no"
    frame.loc[160, "Days"] = np.nan
    assert not _checks(prediction_work.predict(tmp_path, frame, "Late"))
