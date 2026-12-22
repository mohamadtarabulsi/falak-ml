# SPDX-License-Identifier: SUL-1.0
"""What the report of an automatic forecast says about its numbers."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _look
from falak_ml.forecast import auto


def _run(data, horizon, target=None, **change):
    quick = {"preset": None, "models": ["seasonal"], "trust": "none"}
    return auto(
        data,
        horizon,
        target=target,
        quality="fast",
        pretrained=False,
        change={**quick, **change},
    )


def _words(result):
    """Joins the wrapped lines of the report."""
    return " ".join(str(result).split())


def _monthly(step):
    """A yearly pattern on a straight line, 60 months long."""
    dates = pd.date_range("2021-01-01", periods=60, freq="MS")
    noise = np.random.default_rng(0).normal(size=60)
    wave = 100 * np.sin(np.arange(60) * 2 * np.pi / 12)
    sales = 2000 + step * np.arange(60) + wave + noise
    return pd.DataFrame({"Month": dates, "Sales": sales})


@pytest.mark.parametrize(
    ("step", "side", "where"), [(10, "low", "above"), (-10, "high", "below")]
)
def test_a_forecast_that_leans_stays_in_its_range_and_says_so(
    step, side, where
):
    # Last year again misses the growth of twelve months every time.
    result = _run(_monthly(step), 3)
    table = result.forecast
    inside = table["forecast"].between(table["low"], table["high"])
    assert inside.all()
    truth = 2000 + step * np.arange(60, 63)
    truth = truth + 100 * np.sin(np.arange(60, 63) * 2 * np.pi / 12)
    assert np.logical_and(table["low"] < truth, truth < table["high"]).all()
    count = 3 * result.settings.calibration_windows
    text = _words(result)
    assert f"{count} of {count} past forecasts were too {side}, by 1" in text
    assert f"real values are more likely {where} the forecast" in text
    # Many doubtful values do not push this line out of the report.
    rows = [("a", None, None, 1, f"value {n} is odd", "") for n in range(9)]
    findings = pd.DataFrame(rows, columns=result.clean.findings.columns)
    clean = dataclasses.replace(result.clean, findings=findings)
    text = _words(dataclasses.replace(result, clean=clean))
    assert f"more likely {where} the forecast - a: value 0 is odd" in text
    assert "a: value 4 is odd - 4 more" in text


def test_a_forecast_without_a_lean_has_no_such_line():
    result = _run(_monthly(0), 3)
    table = result.forecast
    assert (table["low"] < table["forecast"]).all()
    assert (table["forecast"] < table["high"]).all()
    assert "past forecasts were too" not in _words(result)


def _rare(days=140):
    """Goods that sell on one day in five, in amounts from 1 to 9."""
    rng = np.random.default_rng(4)
    sold = np.where(rng.random(days) < 0.2, rng.integers(1, 10, days), 0)
    dates = pd.date_range("2026-01-01", periods=days)
    return pd.DataFrame({"Date": dates, "Units": sold})


def _miss(errors):
    """Returns the plain average and the one that squares give."""
    return errors.abs().mean(), (errors**2).mean() ** 0.5


def test_the_average_miss_is_an_average_for_rare_sales():
    data = _rare()
    result = _run(data, 7, models=["tsb"], metric="rmsse")
    fitted = result.predictor
    rows = pd.concat(
        [fitted.validation_predictions(), fitted.calibration_predictions()]
    )
    rows = rows[rows["model"] == "ensemble"]
    tested = data.iloc[-len(rows) :]
    assert rows["actual"].sum() == tested["Units"].sum()
    average, root = _miss(rows["actual"] - rows["prediction"])
    # The simple guess is the value of the same day a week earlier.
    week, week_root = _miss(data["Units"].diff(7).iloc[-len(rows) :])
    less = 1 - average / week, 1 - root / week_root
    # Squares alone would hide that last week's value is closer on average.
    assert less[0] < -0.05 and less[1] > 0.05
    text = _words(result)
    share = average / tested["Units"].mean()
    assert f"missed by {average:,.4g} on average, or {share:.0%} of" in text
    assert (
        f"That is {-less[0]:.0%} more than repeating the last season. "
        f"Counting large misses more, that is {less[1]:.0%} less than "
        "repeating the last season." in text
    )


def test_other_goods_get_one_comparison():
    text = _words(_run(_monthly(10), 3))
    assert "That is the same as repeating the last season." in text
    assert "Counting large misses" not in text


def _german():
    """Sales with German dates and decimal commas."""
    dates = pd.date_range("2026-01-01", periods=60)
    sales = [f"{value:.2f}".replace(".", ",") for value in np.arange(60) + 0.5]
    return pd.DataFrame({"Tag": dates.strftime("%d.%m.%Y"), "Umsatz": sales})


def test_notes_name_the_columns_of_the_table(tmp_path):
    path = tmp_path / "umsatz.csv"
    _german().to_csv(path, index=False)
    look = _look.look(str(path), None, None)["from_file"]["report"]
    several = _german().assign(Kosten="1,5")
    both = _words(_run(several, 7, target=["Umsatz", "Kosten"]))
    for text, target in ((look, "Umsatz"), (both, "Umsatz, Kosten")):
        assert "Read 01.03.2026 in Tag as 2026-03-01" in text
        assert f"Read {target} with a decimal comma" in text
