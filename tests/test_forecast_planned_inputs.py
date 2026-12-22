# SPDX-License-Identifier: SUL-1.0
"""Known inputs without a publication date count as planned ahead."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from falak_ml import forecast

_DATES = pd.date_range("2025-01-01", periods=77)
_OPTIONS = {"horizon": 7, "known": ["promo"]}


def _rows() -> pd.DataFrame:
    """Two shops whose sales double on days with a promotion."""
    promo = (np.arange(77) * 7 % 11 < 4).astype(float)
    parts = [
        pd.DataFrame(
            {
                "unique_id": shop,
                "ds": _DATES,
                "y": level * (1 + promo) + np.arange(77) % 7,
                "promo": promo,
            }
        )
        for shop, level in (("east", 20.0), ("west", 50.0))
    ]
    return pd.concat(parts, ignore_index=True)


def _parts() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = _rows()
    late = rows["ds"] >= _DATES[70]
    return rows[~late], rows[late].drop(columns="y")


def _dated(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(known_at=_DATES[0] - pd.Timedelta(1, "D"))


def _predictor(history, future):
    return forecast.Predictor(**_OPTIONS).fit(history).predict(future=future)


def _regression(history, future):
    model = forecast.fit_regression(history, **_OPTIONS)
    return model.predict(future=future)


def _polars(history, future):
    pytest.importorskip("polars")
    model = forecast.fit_polars(
        history, {"linear": LinearRegression()}, lags=[1, 7], **_OPTIONS
    )
    return model.predict(future).to_pandas()


def _one_table(history, future):
    table = pd.concat([history, future], ignore_index=True)
    return forecast.predict(table, **_OPTIONS)


@pytest.mark.parametrize("run", [_predictor, _regression, _polars, _one_table])
def test_the_forecast_equals_the_one_with_an_early_date(run):
    history, future = _parts()
    plain = run(history, future)
    pd.testing.assert_frame_equal(plain, run(_dated(history), _dated(future)))
    assert len(plain[["unique_id", "ds"]].drop_duplicates()) == 14


@pytest.mark.parametrize("run", [_predictor, _regression, _polars])
def test_a_late_date_is_still_refused(run):
    history, future = _parts()
    with pytest.raises(ValueError, match="strictly before|known_at"):
        run(history, future.assign(known_at=_DATES[70]))


def test_grouped_tables_need_no_dates_either():
    history, _ = _parts()
    table = history.rename(columns={"unique_id": "shop"})
    plain, dated = (
        forecast.read_grouped(
            rows, groups=["shop"], targets=["y"], known=["promo"], time="ds"
        )
        for rows in (table, _dated(table))
    )
    assert plain.known == dated.known == ("promo",)
