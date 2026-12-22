# SPDX-License-Identifier: SUL-1.0
"""Recursive training diagnostics compared with independent literal paths."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast.fitted import preprocess_regression


def _data():
    parts = []
    for index, count in enumerate([13, 9, 13]):
        dates = pd.date_range(end="2024-01-13", periods=count)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": str(index),
                    "ds": dates,
                    "y": np.sin(np.arange(count)) + 2 * index,
                    "size": index + 3,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("stats", [("std",), ("mean", "std"), ("mean",)])
def test_expanding_replay_matches_refitting_input_windows(stats):
    data = _data()
    prepared = preprocess_regression(
        data,
        forecast.lag_regression(
            linear_model.Ridge(),
            lags=(1,),
            rolling=(3,),
            expanding=True,
            statistics=stats,
            ewm=0.3,
            offset=2,
            calendar=False,
            scale=True,
        ),
        static=["size"],
    )
    table = prepared.to_frame()
    learner = linear_model.Ridge().fit(
        table[list(prepared.feature_names)].to_numpy(), table.target
    )
    result = prepared.fit(fitted=4).fitted_values()
    expected = []
    for uid, series in data.groupby("unique_id"):
        values = series["y"].to_numpy()
        dates = series.ds.to_list()
        center, scale = values.mean(), values.std()
        for start in range(4, len(series)):
            prefix = list((values[:start] - center) / scale)
            for lead in range(1, min(4, len(series) - start) + 1):
                inputs = [prefix[-1]]
                for window in [prefix[-4:-1], prefix[:-1]]:
                    measures = {
                        "std": np.std(window, ddof=1),
                        "mean": np.mean(window),
                    }
                    inputs.extend(measures[stat] for stat in stats)
                smooth = pd.Series(prefix[:-1]).ewm(alpha=0.3, adjust=False)
                inputs.extend([smooth.mean().iloc[-1], series["size"].iloc[0]])
                value = learner.predict([inputs])[0]
                prefix.append(value)
                target = start + lead - 1
                expected.append(
                    (
                        uid,
                        dates[target],
                        dates[start],
                        lead,
                        values[target],
                        value * scale + center,
                    )
                )
    order = ["unique_id", "origin", "horizon"]
    reference = pd.DataFrame(expected, columns=result.columns)
    pd.testing.assert_frame_equal(
        result.sort_values(order, ignore_index=True),
        reference.sort_values(order, ignore_index=True),
        check_dtype=False,
    )


def test_release_gap_blocks_remaining_leads():
    data = _data().iloc[:13].copy()
    dates = pd.DatetimeIndex(data.ds, freq="D")
    data["known_at"] = dates.shift(-10)
    data.loc[5, "known_at"] = dates[4]
    data["available_at"] = dates
    data.loc[7, "available_at"] = dates[8]
    model = forecast.regression(
        linear_model.Ridge(),
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )
    prepared = preprocess_regression(data, model, known=["size"])
    fit = prepared.fit(fitted=20)
    result = fit.fitted_values()
    table = prepared.to_frame()
    manual = linear_model.Ridge().fit(
        table[list(prepared.feature_names)].to_numpy(), table.target
    )
    count = 0
    for start in range(1, len(data)):
        if start == 8:
            continue
        value = data.y.iloc[start - 1]
        for index in range(start, len(data)):
            if data.known_at.iloc[index] >= dates[start]:
                break
            item = result.loc[
                (result.origin == dates[start]) & (result.ds == dates[index])
            ]
            value = manual.predict([[value, 3]])[0]
            assert item.prediction.item() == pytest.approx(value)
            count += 1
    assert len(result) == count


def test_incompatible_fitted_options():
    data = _data()
    with pytest.raises(ValueError, match="recursive"):
        forecast.fit_regression(
            data, forecast.regression(strategy="direct"), fitted=3
        )
    with pytest.raises(ValueError, match="past"):
        forecast.fit_regression(data, fitted=2, past=["size"])
    with pytest.raises(ValueError, match="fitted"):
        forecast.fit_regression(data, fitted=0)
