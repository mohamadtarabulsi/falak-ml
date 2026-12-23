# SPDX-License-Identifier: SUL-1.0
"""Scores of a predictor on later data in which some outcomes are blank."""

import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_KEYS = ["unique_id", "ds"]
_LEFT = "4 of 9 forecasts have no y and don't count"


def _panel():
    """Builds three stores whose sales follow a plan known in advance."""
    noise = np.random.default_rng(5)
    dates = pd.date_range("2025-01-01", periods=40)
    rows = pd.MultiIndex.from_product([["a", "b", "c"], dates], names=_KEYS)
    data = rows.to_frame(index=False)
    data["promo"] = noise.integers(0, 2, len(data)).astype(float)
    data["known_at"] = pd.Timestamp("2024-12-01")
    data["y"] = 20 + 8 * data["promo"] + noise.normal(size=len(data))
    late = data["ds"] >= dates[-3]
    later = data[late].reset_index(drop=True)
    # One store has a single blank, another has none of its outcomes.
    gappy = later.assign(y=later["y"].mask(later.index.isin([1, 6, 7, 8])))
    return data[~late], later, gappy


@pytest.fixture(name="fitted", scope="module")
def fixture_fitted():
    train, _, _ = _panel()
    return forecast.Predictor(3, known=["promo"], metric="mae").fit(
        train,
        {"ridge": forecast.regression(lags=(1,), windows=(), calendar=False)},
        windows=2,
        calibration_windows=4,
    )


def _joined(fitted, rows):
    """Pairs forecasts with the outcomes that are present."""
    outcomes = rows.dropna(subset="y")[[*_KEYS, "y"]]
    return fitted.predict(rows.drop(columns="y")).merge(outcomes, on=_KEYS)


def test_scores_match_the_rows_with_an_outcome(fitted):
    _, later, gappy = _panel()
    rows = _joined(fitted, gappy)
    error = (rows["prediction"] - rows["y"]).abs()
    with pytest.warns(UserWarning, match=_LEFT) as caught:
        board = fitted.evaluate(gappy.sample(frac=1, random_state=1))
    assert [warning.filename for warning in caught] == [__file__]
    assert board["n"].tolist() == [5, 5]
    assert board["mae"].to_numpy() == pytest.approx(error.mean())
    assert board["wape"].to_numpy() == pytest.approx(
        error.sum() / rows["y"].sum()
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fitted.evaluate(later)["n"].tolist() == [9, 9]


def test_quantile_scores_and_ranges_match_the_same_rows(fitted):
    _, _, gappy = _panel()
    rows = fitted.predict_quantiles(
        gappy.drop(columns="y"), quantiles=(0.3, 0.7), by=()
    ).merge(gappy.dropna(subset="y")[[*_KEYS, "y"]], on=_KEYS)
    gap = rows["y"] - rows["prediction"]
    level = rows["quantile"]
    loss = np.maximum(level * gap, (level - 1) * gap)
    with pytest.warns(UserWarning, match=_LEFT):
        table = fitted.evaluate_quantiles(gappy, quantiles=(0.3, 0.7), by=())
    table = table[table["model"] == "ensemble"].set_index("quantile")
    assert table["n"].tolist() == [5, 5]
    expected = loss.groupby(level).mean()
    pd.testing.assert_series_equal(
        table["pinball"], expected, check_names=False
    )
    with pytest.warns(UserWarning, match=_LEFT):
        table = fitted.evaluate_intervals(gappy, level=0.4, by=())
    assert table["n"].tolist() == [5, 5]


def test_importance_measures_the_same_rows(fitted):
    train, _, gappy = _panel()
    flat = gappy.assign(promo=train["promo"].median())
    with pytest.warns(UserWarning, match=_LEFT):
        table = fitted.feature_importance(gappy, method="replacement")
    for column, rows in (("baseline", gappy), ("perturbed", flat)):
        pairs = _joined(fitted, rows)
        error = (pairs["prediction"] - pairs["y"]).abs().mean()
        assert table.at[0, column] == pytest.approx(error)
    assert table.loc[0, ["n_rows", "n_series"]].tolist() == [5, 2]


def test_absent_rows_count_as_blank_without_known_inputs():
    train, _, gappy = _panel()
    fitted = forecast.Predictor(3, metric="mae").fit(
        train[[*_KEYS, "y"]], preset="fast", windows=1
    )
    # The release time of an unknown outcome is unknown as well.
    late = gappy["ds"] + pd.Timedelta(1, "h")
    late = gappy.assign(available_at=late.where(gappy["y"].notna()))
    with pytest.warns(UserWarning, match=_LEFT):
        blank = fitted.evaluate(late)
    with pytest.warns(UserWarning, match=_LEFT):
        absent = fitted.evaluate(gappy.dropna())
    pd.testing.assert_frame_equal(blank, absent)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda rows: rows.drop(3), "No row for b on 2025-02-07. Add it"),
        (
            lambda rows: pd.concat([rows, rows.iloc[4:5]]),
            "repeated row, b on 2025-02-08. make_future_dataframe",
        ),
        (
            lambda rows: rows.assign(ds=rows["ds"] + pd.Timedelta(1, "D")),
            "Unexpected or repeated row, a on 2025-02-10",
        ),
        (lambda rows: rows.assign(y=np.nan), "every row is blank"),
        (
            lambda rows: rows.assign(available_at=pd.Timestamp("2025-01-01")),
            "available_at cannot precede ds",
        ),
    ],
)
def test_names_the_row_to_correct(fitted, change, message):
    _, later, _ = _panel()
    with pytest.raises(ValueError, match=message):
        fitted.evaluate(change(later))
