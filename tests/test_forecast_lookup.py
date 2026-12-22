# SPDX-License-Identifier: SUL-1.0
"""Checks event-conditioned lags against publication-aware date scans."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml.forecast import backtest
from falak_ml.forecast import predict
from falak_ml.forecast import run
from falak_ml.forecast.lookup import lookup_lag_features
from falak_ml.forecast.lookup import lookup_regression


def _panel(count=32, future=3):
    dates = pd.date_range("2024-01-01", periods=count + future)
    index = np.arange(len(dates))
    item = pd.DataFrame(
        {
            "ds": dates,
            "known_at": pd.Timestamp("2023-12-01"),
            "available_at": dates,
            "y": np.where(index >= count, np.nan, index + 1.0),
            "event": (index % 7) // 3,
            "promo": (index % 5) == 1,
        }
    )
    item["promo"] = item["promo"].astype(int)
    other = item.assign(y=item.y + 100, event=item.event % 2)
    return pd.concat(
        [item.assign(unique_id="b"), other.assign(unique_id="a")],
        ignore_index=True,
    )


@pytest.mark.parametrize("lead", [1, 3, 10**30])
def test_arbitrary_events_match_release_scan(lead):
    """Compares ranks to a separate search with shuffled, late observations."""
    data = _panel()
    data.loc[3, "available_at"] = data.ds[14]
    data.loc[8, "known_at"] = data.ds[12]
    data.loc[12, "known_at"] = data.ds[12]
    data.loc[13, "known_at"] = data.ds[15]
    data = data.sample(frac=1.0, random_state=11)
    data.index = np.zeros(len(data), dtype=int)
    result = lookup_lag_features(
        data, by=("event", "promo"), lags=(2, 1), lead=lead
    )
    assert list(result) == ["unique_id", "ds", "lookup_lag2", "lookup_lag1"]
    expected = []
    for _, group in data.sort_values(["unique_id", "ds"]).groupby("unique_id"):
        for index, row in enumerate(group.itertuples()):
            matches = []
            if index + 1 >= lead:
                origin = group.ds.iloc[index + 1 - lead]
                if row.known_at < origin:
                    matches = (
                        group.loc[
                            (group.event == row.event)
                            & (group.promo == row.promo)
                            & (group.known_at < origin)
                            & (group.available_at < origin),
                            "y",
                        ]
                        .dropna()
                        .tolist()
                    )
            expected.append(([np.nan, np.nan] + matches)[-2:])
    np.testing.assert_equal(result.iloc[:, -2:].to_numpy(), np.array(expected))


def test_late_observation_ranks_by_event_time():
    data = _panel(8, 1).iloc[:9].assign(event=1)
    data.loc[2, "available_at"] = data.ds[4]
    data.loc[3, "known_at"] = data.ds[5]
    result = lookup_lag_features(data, by=["event"], lags=[1, 2, 3])
    np.testing.assert_equal(result.iloc[4, 2:].to_numpy(float), [2, 1, np.nan])
    np.testing.assert_equal(result.iloc[5, 2:].to_numpy(float), [5, 3, 2])
    np.testing.assert_equal(result.iloc[6, 2:].to_numpy(float), [6, 5, 4])


class _CopyFeature(base.RegressorMixin, base.BaseEstimator):
    """Reports one design column, exposing the actual inputs to each model."""

    examples = []

    def __init__(self, column=1):
        self.column = column

    def fit(self, design, targets):
        """Records the exact training examples for release checks."""
        self.examples.append((design.copy(), targets.copy()))
        return self

    def predict(self, design):
        """Copies a column without fitting coefficients."""
        return design[:, self.column]


def _recipe(column=1, **kwargs):
    return lookup_regression(
        _CopyFeature(column),
        by=("event",),
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        **kwargs,
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_fixed_origin_and_publication_bridge(strategy):
    """A fixed model cannot consume actuals inside the bridge or later."""
    data = _panel()
    data["available_at"] = data.ds + pd.to_timedelta(2, unit="D")
    data["event"] = 1
    data.loc[[31, 29], "event"] = 2
    data.loc[33, "event"] = 2
    data.loc[34, "event"] = 7
    models = {"event": _recipe(strategy=strategy)}
    output = predict(data, models, horizon=3, known=("event",))
    np.testing.assert_equal(
        output.prediction.to_numpy(), [130, 130, 130, 29, 30, 0]
    )
    altered = data.copy()
    altered.loc[altered.ds.isin(data.ds.iloc[30:32]), "y"] = -1000.0
    rerun = predict(altered, models, horizon=3, known=("event",))
    np.testing.assert_equal(
        rerun.prediction.to_numpy(), output.prediction.to_numpy()
    )
    flags = predict(
        data,
        {"seen": _recipe(2, strategy=strategy)},
        horizon=3,
        known=("event",),
    )
    np.testing.assert_equal(flags.prediction.to_numpy(), [1, 1, 1, 1, 1, 0])


def test_direct_training_aligns_lags_and_masks_unpublished_keys():
    """A feature's event code must itself be known at the training origin."""
    data = _panel(9, 3).iloc[:12].assign(event=0)
    data.loc[2, "known_at"] = data.ds[5]
    _CopyFeature.examples.clear()
    predict(data, {"event": _recipe()}, horizon=3, known=("event",))
    assert len(_CopyFeature.examples) == 3
    for lead, (design, labels) in enumerate(_CopyFeature.examples, 1):
        expected = []
        for target in range(lead, 9):
            origin = data.ds[target + 1 - lead]
            if data.known_at[target] >= origin:
                continue
            prior = data.loc[(data.ds < origin) & (data.known_at < origin), "y"]
            expected.append([target + 1 - lead, prior.iloc[-1], 1, target + 1])
        np.testing.assert_equal(np.column_stack((design, labels)), expected)


@pytest.mark.parametrize("drop", [True, False])
def test_stacked_lookup_checks_publication_before_dropping_keys(drop):
    """Raw event columns and encoded lookups require the same releases."""
    data = _panel(9, 3).iloc[:12].copy()
    data.loc[4, "known_at"] = data.ds[3]
    _CopyFeature.examples.clear()
    model = _recipe(strategy="stacked", drop=drop)
    predict(data, {"event": model}, horizon=3, known=("event",))
    assert len(_CopyFeature.examples) == 1
    design, labels = _CopyFeature.examples[0]
    expected = [
        (lead, data.y[target])
        for lead in (1, 2, 3)
        for target in range(lead, 9)
        if data.known_at[target] < data.ds[target + 1 - lead]
    ]
    np.testing.assert_equal(np.column_stack((design[:, -1], labels)), expected)


def test_run_matches_backtest_and_predict_with_extra_columns():
    data = _panel()
    data["observed"] = data.y + 1
    data["class"] = data.unique_id
    args = dict(
        models={
            "ridge": lookup_regression(by=["event"], lookup_lags=[1, 3]),
            "stack": lookup_regression(
                by=["event", "promo"], drop=False, strategy="stacked"
            ),
        },
        horizon=3,
        known=["promo", "event"],
        past=["observed"],
        categorical=["class"],
    )
    validation = dict(windows=3, level=None, select=False, ensemble=False)
    result = run(data, **args, **validation)
    historical = backtest(data, **args, **validation)
    future = predict(data, **args)
    pd.testing.assert_frame_equal(result.backtest, historical)
    np.testing.assert_allclose(result.future.prediction, future.prediction)
    assert np.isfinite(historical.prediction).all()
    assert len(historical) == 36


def test_plain_frames_and_retained_event_key():
    data = _panel(9, 3).iloc[:12][["unique_id", "ds", "y", "event"]]
    history = data.iloc[:9]
    future = data.iloc[9:].drop(columns="y")
    result = _recipe(drop=False)(history, future, freq="D")
    np.testing.assert_equal(
        result.prediction.to_numpy(), future.event.to_numpy()
    )


@pytest.mark.parametrize(
    "by", ["event", ["x", "x"], [], [""], ["ds"], ["y"], ["event_at"]]
)
def test_event_keys(by):
    with pytest.raises(ValueError, match="by"):
        lookup_regression(by=by)


@pytest.mark.parametrize("lags", [[], [0], [True], [1, 1], None])
def test_event_lags(lags):
    with pytest.raises(ValueError):
        lookup_regression(by=["event"], lookup_lags=lags)


def test_invalid_options_and_missing_history():
    with pytest.raises(ValueError, match="direct"):
        lookup_regression(by=["event"], strategy="recursive")
    with pytest.raises(TypeError, match="drop"):
        lookup_regression(by=["event"], drop="yes")
    with pytest.raises(ValueError, match="known"):
        predict(_panel(), {"event": _recipe()}, horizon=1)
    with pytest.raises(ValueError, match="observations"):
        predict(_panel(2), {"event": _recipe()}, horizon=2, known=["event"])
    with pytest.raises(ValueError, match="known_at"):
        predict(
            _panel().assign(known_at=pd.Timestamp("2030-01-01")),
            {"event": _recipe()},
            horizon=2,
            known=["event"],
        )


def test_rescaled_prediction_overflow():
    """Finite model outputs may overflow when returned to target units."""
    recipe = lookup_regression(
        _CopyFeature(1),
        by=["event"],
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=True,
        drop=False,
    )
    with pytest.raises(ValueError, match="Rescaled predictions"):
        predict(
            _panel().assign(event=1e308),
            {"event": recipe},
            horizon=2,
            known=["event"],
        )
