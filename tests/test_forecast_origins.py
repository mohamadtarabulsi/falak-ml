# SPDX-License-Identifier: SUL-1.0
"""Exercise explicit out-of-sample dates on common and staggered panels."""

import datetime

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")


def _data():
    days = pd.date_range("2025-01-01", periods=67)
    return pd.concat(
        [
            pd.DataFrame(
                {"unique_id": i, "ds": days, "y": np.arange(67) + i}
            ).iloc[5 * i :]
            for i in (1, 2)
        ],
        ignore_index=True,
    )


def _recipe():
    return forecast.regression(lags=(1, 2), windows=(), calendar=False)


def _requests():
    return pd.DataFrame(
        {
            "unique_id": [1, 2, 1],
            "origin": ["2025-02-02", "2025-02-04", "2025-02-05"],
        }
    )


def test_explicit_dates_match_rolling_windows():
    """Counts a cutoff as the first unknown target, including UTC offsets."""
    data = _data()
    dates = pd.date_range(
        data.ds.max() - pd.Timedelta(5, "D"), periods=3, freq="2D"
    )
    rolling = forecast.backtest_staggered(data, _recipe(), horizon=2)
    for cutoffs in (
        dates[::-1],
        dates.date.tolist(),
        dates.tz_localize("UTC").tz_convert("US/Eastern"),
    ):
        chosen = forecast.backtest_staggered(
            data, _recipe(), horizon=2, cutoffs=cutoffs
        )
        pd.testing.assert_frame_equal(rolling, chosen)


def test_individual_dates_match_manual_refits_and_archive(tmp_path):
    """Replays each issue independently, then checks the persisted evidence."""
    data = _data()
    requests = _requests()
    fit = forecast.Predictor(2).fit(
        data, {"ridge": _recipe()}, cutoffs=requests, calibration_windows=2
    )
    rows = fit.validation_predictions().query("model == 'ridge'")
    assert len(rows) == 6
    for key, date in requests.itertuples(index=False):
        expected = forecast.predict_staggered(
            data.loc[data.ds < date], _recipe(), horizon=2
        )
        subset = rows[(rows.origin == date) & (rows.unique_id == str(key))]
        assert subset.horizon.tolist() == [1, 2]
        np.testing.assert_allclose(
            subset.prediction,
            expected[expected.unique_id == str(key)].prediction,
        )
    assert rows.ds.max() < fit.calibration_predictions().origin.min()
    path = tmp_path / "predictor.zip"
    fit.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        restored.validation_predictions(), fit.validation_predictions()
    )
    pd.testing.assert_frame_equal(restored.predict(), fit.predict())


def test_late_donor_targets_and_future_values_cannot_change_prediction():
    """A late donor publication remains invisible at its exact issue time."""
    data = _data()
    data["available_at"] = data.ds
    request = _requests().iloc[:1]
    late = (data.unique_id == 2) & (data.ds == "2025-01-31")
    data.loc[late, "available_at"] = pd.Timestamp("2025-02-02")
    before = forecast.backtest_staggered(data, _recipe(), cutoffs=request)
    data.loc[late | (data.ds >= "2025-02-02"), "y"] += 1000
    after = forecast.backtest_staggered(data, _recipe(), cutoffs=request)
    assert after.actual.iloc[0] != before.actual.iloc[0]
    np.testing.assert_array_equal(before.prediction, after.prediction)


@pytest.mark.parametrize(
    "cutoffs, message",
    [
        ([], "nonempty"),
        (_requests().iloc[:0], "nonempty"),
        (["2025-02-02", "2025-02-02T01:00+01:00"], "distinct"),
        (_requests().iloc[[0, 0]], "distinct"),
        (_requests().rename(columns={"origin": "ds"}), "unique_id and origin"),
        (_requests().assign(extra=True), "unique_id and origin"),
        (_requests().assign(unique_id=8), "complete horizons"),
        (["2025-01-10"], "complete horizons"),
        (["2025-03-08"], "complete horizons"),
        (["2025-02-30"], "ISO"),
        (["2025-02-05", None], "ISO"),
        ("2025-02-02", "sequence"),
        (datetime.date(2025, 2, 3), "sequence"),
    ],
)
def test_never_drops_requests_silently(cutoffs, message):
    with pytest.raises(ValueError, match=message):
        forecast.backtest_staggered(
            _data(), _recipe(), horizon=2, cutoffs=cutoffs
        )


@pytest.mark.parametrize("settings", [{"windows": 3}, {"step": 2}])
def test_rejects_ambiguous_dates(settings):
    with pytest.raises(ValueError, match="windows or step"):
        forecast.Predictor(2).fit(
            _data(), {"ridge": _recipe()}, cutoffs=_requests(), **settings
        )


@pytest.mark.parametrize("delayed", [True, False])
def test_cutoffs_cannot_borrow_from_calibration(delayed):
    data = _data()
    first_reserved = data.ds.max() - pd.Timedelta(3, "D")
    cutoff = first_reserved - pd.Timedelta(1, "D")
    if delayed:
        cutoff -= pd.Timedelta(2, "D")
        data["available_at"] = data.ds
        data.loc[data.ds == cutoff, "available_at"] = first_reserved
    with pytest.raises(ValueError, match="complete horizons"):
        forecast.Predictor(2).fit(
            data, {"ridge": _recipe()}, cutoffs=[cutoff], calibration_windows=2
        )
