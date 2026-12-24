# SPDX-License-Identifier: SUL-1.0
"""Inputs with blank cells and words."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast

_DATES = pd.date_range("2025-01-01", periods=97)
_LATE = _DATES[90]


def _rows() -> pd.DataFrame:
    """Two shops that sell more in the sun and in the heat."""
    generator = np.random.default_rng(3)
    parts = []
    for shop, region in (("a", "north"), ("b", "south")):
        weather = generator.choice(["rain", "snow", "sun"], 97)
        heat = generator.normal(size=97)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": shop,
                    "ds": _DATES,
                    "y": 20 + 5 * (weather == "sun") + 3 * heat,
                    "weather": weather,
                    "heat": heat,
                    "region": region,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _split(rows):
    late = rows["ds"] >= _LATE
    return rows[~late], rows[late].drop(columns="y")


def _flags(rows):
    """Writes the inputs of the words by hand."""
    rows = rows.copy()
    for column in ("weather", "region"):
        for word in sorted(_rows()[column].unique()):
            rows[f"{column}={word}"] = (rows[column] == word).astype(float)
    return rows.drop(columns=["weather", "region"])


def _fit(rows, known, static=()):
    """Trains one model that surely reads the inputs."""
    models = {"m": forecast.regression()}
    predictor = forecast.Predictor(7, known=known, static=static)
    return predictor.fit(rows, models, windows=2)


_WEATHER = ("weather=rain", "weather=snow", "weather=sun")


def test_words_equal_one_input_per_word(tmp_path):
    """Predictors learn the words once and keep them when saved."""
    history, plan = _split(_rows())
    regions = ("region=north", "region=south")
    by_hand = _fit(_flags(history), (*_WEATHER, "heat"), regions)
    words = _fit(history, ["weather", "heat"], ["region"])
    expected = by_hand.predict(_flags(plan))
    pd.testing.assert_frame_equal(words.predict(plan), expected)
    words.save(tmp_path / "shop.falak")
    restored = forecast.Predictor.load(tmp_path / "shop.falak")
    pd.testing.assert_frame_equal(restored.predict(plan), expected)
    # The sun brings five more.
    sunny = words.predict(plan.assign(weather="sun"))["prediction"]
    rainy = words.predict(plan.assign(weather="rain"))["prediction"]
    assert 4 < (sunny - rainy).mean() < 6


@pytest.mark.parametrize(
    "run",
    [
        lambda rows, names: forecast.predict(rows, horizon=7, known=names),
        lambda rows, names: forecast.backtest(
            rows.dropna(subset="y"),
            {"m": forecast.regression()},
            horizon=7,
            windows=2,
            known=names,
        ),
        lambda rows, names: forecast.fit_regression(
            rows.dropna(subset="y"), horizon=7, known=names
        ).predict(future=rows[rows["ds"] >= _LATE].drop(columns="y")),
    ],
)
def test_tables_with_words_work_in_every_function(run):
    rows = _rows()
    rows["y"] = rows["y"].where(rows["ds"] < _LATE)
    expected = run(_flags(rows), _WEATHER)
    pd.testing.assert_frame_equal(run(rows, ["weather"]), expected)


def test_a_new_word_counts_as_none_of_the_known_ones():
    history, plan = _split(_rows())
    fitted = _fit(history, ["weather"])
    plan = plan.assign(weather="hail")
    with pytest.warns(UserWarning, match="weather holds hail, which"):
        rows = fitted.predict(plan)
    assert rows["prediction"].notna().all()


def test_words_can_be_chosen_by_lead():
    history, plan = _split(_rows())
    model = forecast.regression(strategy="direct")
    choice = {1: ["weather"], 2: ["heat"]}
    fitted = forecast.fit_regression(
        history,
        model,
        horizon=2,
        known=["weather", "heat"],
        known_by_horizon=choice,
    )
    plan = plan[plan["ds"] <= _DATES[91]]
    first = fitted.predict(future=plan)
    other = fitted.predict(future=plan.assign(weather="snow"))
    changed = first["prediction"] != other["prediction"]
    assert set(first.loc[changed, "ds"]) <= {_LATE}
    assert changed.any()


def test_a_past_forecast_cannot_use_an_input_that_starts_later():
    """The first blanks take the first value, which that date didn't know."""
    history, _ = _split(_rows())
    late = history.copy()
    late.loc[late.unique_id.eq("b") & (late.ds < _DATES[80]), "heat"] = np.nan
    models = {"m": forecast.regression()}
    options = {"horizon": 1, "past": ["heat"]}
    with pytest.warns(UserWarning, match="heat .80 rows"):
        with pytest.raises(ValueError) as error:
            forecast.backtest(late, models, windows=10, **options)
        rows = forecast.backtest(late, models, windows=9, **options)
    assert str(error.value) == (
        "The forecast from 2025-03-22 can't use heat, whose first value for b "
        "is on 2025-03-22. Test fewer past dates, or leave heat out"
    )
    assert rows.origin.min() == _DATES[81]


def _filled(rows):
    return rows.assign(heat=rows.groupby("unique_id")["heat"].ffill().bfill())


@pytest.mark.parametrize("role", ["known", "past"])
def test_a_blank_past_cell_takes_the_value_before(role):
    history, plan = _split(_rows())
    holes = history.copy()
    holes.loc[holes.index[[0, 5, 6, 60, 120]], "heat"] = np.nan
    shuffled = holes.sample(frac=1, random_state=1)

    def run(rows):
        model = forecast.regression(strategy="direct")
        fitted = forecast.fit_regression(
            rows, model, horizon=7, **{role: ["heat"]}
        )
        return fitted.predict(future=plan if role == "known" else None)

    with pytest.warns(UserWarning, match=r"before them: heat \(5 rows\)"):
        actual = run(shuffled)
    pd.testing.assert_frame_equal(actual, run(_filled(holes)))


def test_blank_cells_of_the_plan_stop_the_forecast():
    history, plan = _split(_rows())
    fitted = _fit(history, ["heat", "weather"])
    for column in ("heat", "weather"):
        hole = plan.assign(**{column: plan[column].where(plan["ds"] > _LATE)})
        with pytest.raises(ValueError, match=f"{column}.*2 of 14.*blank"):
            fitted.predict(hole)


def test_polars_models_fill_past_blanks_too():
    pytest.importorskip("polars")
    history, plan = _split(_rows())
    holes = history.copy()
    holes.loc[holes.index[[0, 5, 6, 60, 120]], "heat"] = np.nan

    def run(rows):
        options = {"horizon": 7, "known": ["heat"], "past": ["old"]}
        rows = rows.assign(old=rows["heat"] * 2)
        model = {"ridge": Ridge()}
        return forecast.fit_polars(rows, model, **options).predict(plan)

    with pytest.warns(UserWarning, match=r"before them: (heat|old) \(5 rows"):
        actual = run(holes)
    assert actual.equals(run(_filled(holes)))


def test_a_column_that_is_not_all_words_is_refused():
    history, _ = _split(_rows())
    mixed = history["heat"].astype(object)
    mixed.iloc[4] = "4;5"
    with pytest.raises(ValueError, match="not '4;5'"):
        _fit(history.assign(heat=mixed), ["heat"])
    many = [f"day {index}" for index in range(len(history))]
    with pytest.raises(ValueError, match="180 different words"):
        _fit(history.assign(note=many), ["note"])
    twice = forecast.Predictor(7, known=["weather"], categorical=["weather"])
    with pytest.raises(ValueError, match="listed twice. Leave it out of cat"):
        twice.fit(history)
