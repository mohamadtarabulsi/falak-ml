# SPDX-License-Identifier: SUL-1.0
"""The choices on tables with known answers stay as good as they were."""

import pytest

from benchmarks import auto_choices


def _case(name: str) -> auto_choices.Case:
    return next(case for case in auto_choices.cases() if case.name == name)


@pytest.mark.parametrize(
    "name",
    [
        *("telco_churn", "ames_housing", "hotel_bookings", "retail_inventory"),
        *(
            "bike_days",
            "machine_life",
            "job_training",
            "robyn",
            "load_forecast",
        ),
        *("music_plays", "challenger", "wholesale"),
    ],
)
def test_every_choice_is_the_one_of_an_expert(name, tmp_path):
    """One table of each kind, with the names of a public one."""
    found = auto_choices.score(_case(name), str(tmp_path))
    assert all(good for good, _ in found.values()), found


def test_a_wrong_answer_lowers_the_score(tmp_path):
    """The expert's answers decide, not whatever Falak ML picks."""
    case = _case("ames_housing")
    case.roles["answer"] = ["LotArea"]
    good, given = auto_choices.score(case, str(tmp_path))["answer"]
    assert not good
    assert given == "SalePrice"


def test_the_held_out_tables_are_new():
    """No table is in both lists."""
    known = {tuple(case.columns) for case in auto_choices.cases()}
    held = auto_choices.cases(auto_choices.HELD_OUT)
    assert len(held) >= 40
    assert not known & {tuple(case.columns) for case in held}
