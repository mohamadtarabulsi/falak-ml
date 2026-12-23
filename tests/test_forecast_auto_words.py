# SPDX-License-Identifier: SUL-1.0
"""Words of input columns that are spelled in several ways, or are new."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _auto_engine as engine
from falak_ml.forecast import _auto_trials
from falak_ml.forecast import advanced, auto

_QUICK = {
    "preset": None,
    "models": ["seasonal", "ridge"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 4,
}
_AHEAD = 7


@pytest.fixture(autouse=True, scope="module")
def fixture_one_judge():
    """Lets one quick model decide whether an input helps."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_auto_trials, "_POOLED", ("ridge",))
        yield


def _shop(last=70):
    """Sales that rise by half on some days, and which days these are."""
    dates = pd.date_range("2026-02-02", periods=last + _AHEAD)
    rng = np.random.default_rng(3)
    promo = rng.random(len(dates)) < 0.3
    promo[-_AHEAD:] = [True, False, False, True, False, True, False]
    truth = 100 * (1 + 0.5 * promo)
    sales = truth + rng.normal(size=len(dates))
    sales[last:] = np.nan
    return pd.DataFrame({"Date": dates, "Sales": sales}), promo, truth


def _marked(yes, no, plan_yes=None, plan_no=None, last=70):
    """A table whose plan may spell the promotion in its own way."""
    table, promo, truth = _shop(last)
    ahead = np.arange(len(promo)) >= last
    marks = np.where(ahead, plan_yes or yes, yes)
    blanks = np.where(ahead, plan_no or no, no)
    table["Promo"] = np.where(promo, marks, blanks)
    return table, truth[last:]


def _run(data, **change):
    return auto(
        data,
        _AHEAD,
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
        progress=False,
    )


def _said(result):
    return " ".join(str(result).split())


def _follows(result, truth):
    np.testing.assert_allclose(result.forecast["forecast"], truth, rtol=0.05)


@pytest.fixture(name="settings", scope="module")
def fixture_settings():
    """Settings of a run in which only promotions are marked."""
    settings = _run(_marked("yes", "")[0]).settings
    assert settings.known == ["Promo=yes"]
    return settings


@pytest.mark.parametrize(
    ("words", "noted"),
    [
        (("yes", "", "Yes"), "Yes / yes"),
        (("yes", "", "yes "), ""),
        (("x", "", "X"), "X / x"),
        (("yes", "no", "Yes", "No"), "No / no and Yes / yes"),
        (("yes", "no", " yes", "no  "), ""),
        (("yes", "no"), ""),
    ],
)
def test_a_plan_may_spell_words_in_its_own_way(settings, words, noted):
    data, truth = _marked(*words)
    name = f"Promo={words[0]}"
    flags = {"Promo": [words[0]] if words[1] else ["", words[0]]}
    chosen = dataclasses.replace(settings, flags=flags, known=[name])
    prepared = engine.prepare(data, chosen)
    np.testing.assert_array_equal(prepared.future[name], truth > 100)
    text = "Words that differ only in capitals count as one"
    notes = [f"Promo holds {noted}. {text}"] if noted else []
    assert [note for note in prepared.clean.notes if "capitals" in note] == (
        notes
    )
    assert not prepared.doubts


def test_two_spellings_in_the_past_and_the_plan_are_one_word():
    data, truth = _marked("yes", "no")
    other = data.index % 3 == 0
    data["Promo"] = data["Promo"].mask(other, data["Promo"].str.upper() + " ")
    result = _run(data)
    assert result.settings.flags == {"Promo": ["yes"]}
    assert result.settings.known == ["Promo=yes"]
    _follows(result, truth)
    assert "- Promo holds NO / no and YES / yes. Words that" in _said(result)
    assert "Please check" not in _said(result)


def test_spellings_do_not_make_too_many_words_or_a_word_that_varies():
    data, truth = _marked("yes", "")
    spellings = ["yes", "Yes", "YES", "yEs", "yeS", "YEs", "yES", "YeS", "yes "]
    promo = data["Promo"].eq("yes")
    data.loc[promo, "Promo"] = np.resize(spellings, promo.sum())
    data["Open"] = np.resize(["Open", "open"], len(data))
    result = _run(data)
    assert result.settings.flags == {"Promo": ["", "yes"]}
    assert "Open: not used, as it is always the same" in _said(result)
    _follows(result, truth)


def test_a_new_word_in_the_plan_is_named_with_what_it_counts_as():
    data, _ = _marked("10% off", "", "20% off")
    result = _run(data)
    assert result.settings.known == ["Promo=10% off"]
    # Nothing is known about the new word, so its days count as usual ones.
    _follows(result, np.repeat(100, _AHEAD))
    text = (
        "Promo holds 20% off in the dates to forecast and never before, so it "
        "counts as no. Check the spelling, as the forecast knows nothing "
        "about a new word"
    )
    assert f"Please check - {text}" in _said(result)


@pytest.mark.parametrize(
    ("words", "plan", "counts"),
    [
        (["big", "small"], "huge", "it counts as big"),
        (["big", "small"], "BIG", ""),
        (["big", "none", "small"], "huge", "it counts as none of big, none"),
        (["none", "small"], "no", ""),
    ],
)
def test_a_new_word_beside_words_without_blanks(settings, words, plan, counts):
    data = _shop()[0]
    data["Size"] = np.resize(words, len(data))
    data.loc[data.index[-2:], "Size"] = plan
    listed = words[1:] if len(words) == 2 else words
    known = [f"Size={word}" for word in listed]
    chosen = dataclasses.replace(settings, flags={"Size": listed}, known=known)
    doubts = engine.prepare(data, chosen).doubts
    assert len(doubts) == bool(counts)
    if counts:
        assert doubts[0].startswith(f"Size holds {plan} in the dates to")
        assert counts in doubts[0]
    # An input that ends with the target takes nothing from the plan.
    chosen = dataclasses.replace(chosen, known=[], past=known)
    assert not engine.prepare(data, chosen).doubts


def test_saved_settings_read_the_words_of_a_newer_table(settings):
    data, truth = _marked("Yes", "", "YES ", "no", last=77)
    result = advanced(data, settings, progress=False)
    _follows(result, truth)
    # A no in place of a blank says the same, so nothing needs a look.
    assert "Please check" not in _said(result)


def test_saved_settings_name_a_word_that_they_do_not_list(settings):
    data, _ = _marked("yes", "", last=77)
    late = data["Date"].gt("2026-04-10")
    data["Promo"] = data["Promo"].mask(late & data["Promo"].ne(""), "Easter")
    text = (
        "Promo holds Easter, which the settings do not list, so it counts as "
        "no. Start again with an automatic forecast to learn from it"
    )
    assert engine.prepare(data, settings).doubts == [text]


def test_codes_that_differ_in_case_are_not_merged_in_silence():
    data, promo, _ = _shop()
    data["Shift"] = np.where(promo, "a", "A")
    data.loc[data.index % 4 == 0, "Shift"] = "b"
    # Shorter shifts sell less, so the column is worth its place.
    data.loc[data["Shift"].eq("b"), "Sales"] *= 0.6
    text = "Shift holds A / a. Words that differ only in capitals count as one"
    result = _run(data)
    assert text in _said(result)
    # Settings that list both keep them apart.
    apart = dataclasses.replace(
        result.settings,
        flags={"Shift": ["a", "A"]},
        known=["Shift=a", "Shift=A"],
        past=[],
    )
    prepared = engine.prepare(data, apart)
    same = prepared.history["Shift=a"].eq(1).to_numpy()
    assert (same == data["Shift"][:70].eq("a")).all()
    assert not any("capitals" in note for note in prepared.clean.notes)
    one = dataclasses.replace(apart, flags={"Shift": ["a"]}, known=["Shift=a"])
    prepared = engine.prepare(data, one)
    same = prepared.history["Shift=a"].eq(1).to_numpy()
    assert (same == data["Shift"][:70].ne("b")).all()
    assert text in prepared.clean.notes


def test_a_list_of_sales_may_spell_the_word_of_a_day_in_two_ways():
    data, truth = _marked("yes", "no")
    half = data.assign(Sales=data["Sales"] / 2)
    other = half.assign(Promo=half["Promo"].str.capitalize())
    result = _run(pd.concat([half, other], ignore_index=True), series=[])
    # Both spellings are as common, so either may name the input.
    assert [*map(str.lower, result.settings.known)] == ["promo=yes"]
    assert result.settings.combine == "sum"
    _follows(result, truth)


def test_a_fixed_label_may_be_spelled_in_two_ways():
    data = _shop()[0]
    north = data.assign(Store="a", Region=np.resize(["North", "north "], 77))
    south = data.assign(Store="b", Region="South")
    data = pd.concat([north, south], ignore_index=True)
    result = _run(data)
    assert result.settings.categorical == ["Region"]
    regions = result.prepared.history.groupby("unique_id")["Region"]
    assert regions.nunique().tolist() == [1, 1]
    assert "Region holds North / north. Words that" in _said(result)
