# SPDX-License-Identifier: SUL-1.0
"""Checks sampled direct training and full-horizon predictions."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn import base, linear_model

from falak_ml.forecast import run
from falak_ml.forecast.masked_tabular import (
    _lag_design,
    _sample_hidden,
    masked_tabular,
)


class _Probe(base.RegressorMixin, base.BaseEstimator):
    """Records the exact rows received by each fitted clone."""

    calls = []

    def __init__(self, column):
        self.column = column

    def fit(self, features, labels):
        """Keeps the training design for inspection."""
        self.examples_ = features.copy(), labels.copy()
        return self

    def predict(self, features):
        """Returns one specified input column unchanged."""
        self.calls.append((*self.examples_, features.copy()))
        return features[:, self.column]


def _frames(count=8, steps=3):
    dates = pd.date_range("2024-01-01", periods=count + steps)
    panel = pd.DataFrame({"unique_id": "a", "ds": dates})
    history = panel.iloc[:count].assign(y=np.arange(count) + 100.0)
    return history, panel.iloc[count:].reset_index(drop=True)


def test_complete_context_reproduces_reference_mask():
    # Recorded from DirectTabularModel._mask_df, AutoGluon 1.6.4.
    target = np.arange(4, 16)
    hidden = _sample_hidden(target, 4, seed=123)
    design = _lag_design(
        np.arange(16).reshape(1, 16),
        np.arange(1, 5),
        np.zeros(len(target), dtype=int),
        target,
        hidden,
    )
    assert np.isnan(design).sum(axis=1).tolist() == [
        0,
        2,
        2,
        0,
        3,
        0,
        1,
        0,
        1,
        0,
        1,
        3,
    ]


def test_direct_inputs_cover_known_lags_only():
    history, future = _frames()
    lags = (1, 2, 4, 12)
    model = masked_tabular(_Probe(4), lags=lags, calendar=False)
    result = model(history, future, freq="D")
    assert result.prediction.tolist() == [1, 2, 3]
    design, labels, inputs = _Probe.calls[-1]
    np.testing.assert_array_equal(labels, history.y.iloc[1:])
    for row, label in zip(design, labels, strict=True):
        lead = int(row[-2])
        target = int(label - 100)
        assert 1 <= lead <= min(target, len(future))
        expected = [
            label - lag if lead <= lag <= target else np.nan for lag in lags
        ]
        np.testing.assert_array_equal(row[:-2], expected)
        assert row[-1] == label - lead
    np.testing.assert_array_equal(
        inputs,
        [
            [107, 106, 104, np.nan, 1, 107],
            [np.nan, 107, 105, np.nan, 2, 107],
            [np.nan, np.nan, 106, np.nan, 3, 107],
        ],
    )


def test_files_from_before_the_latest_value_forecast_the_same():
    """Old files hold no such setting and were trained without the column."""
    history, future = _frames()
    old = masked_tabular(_Probe(1), lags=(4,), calendar=False, latest=False)
    del old.__dict__["latest"]
    restored = pickle.loads(pickle.dumps(old))
    assert restored(history, future, freq="D").prediction.tolist() == [1, 2, 3]
    design, _, inputs = _Probe.calls[-1]
    assert design.shape[1] == inputs.shape[1] == 2


def test_early_targets_redraw_and_short_histories():
    targets = np.arange(1, 21)
    hidden = _sample_hidden(targets, 1000, seed=91)
    assert (hidden < targets).all()
    assert hidden[0] == 0
    np.testing.assert_array_equal(
        hidden, _sample_hidden(targets, 1000, seed=91)
    )
    assert not np.array_equal(hidden, _sample_hidden(targets, 1000, seed=92))
    history, future = _frames(count=2)
    result = masked_tabular(lags=(40,))(history, future, freq="D")
    assert result.prediction.tolist() == [101] * 3


def test_strict_simulated_release_and_missing_examples():
    history, future = _frames(count=6, steps=1)
    dates = list(history.ds)
    # The first label blocks the entire prefix through the third date.
    history.attrs["forecast_releases"] = (dates[2], *dates[1:])
    history.attrs["forecast_known_at"] = (dates[0],) * 3 + (
        dates[3],
        dates[0],
        dates[0],
    )
    model = masked_tabular(_Probe(1), lags=(1,), calendar=False)
    model(history.assign(dummy=1), future.assign(dummy=2), freq="D")
    _, labels, _ = _Probe.calls[-1]
    np.testing.assert_array_equal(labels, [104, 105])
    history.attrs["forecast_known_at"] = tuple(dates)
    with pytest.raises(ValueError, match="No released examples"):
        model(history.assign(dummy=1), future.assign(dummy=2), freq="D")


def _sales():
    dates = pd.date_range("2024-01-01", periods=33)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": np.r_[np.arange(30) + base_value, [np.nan] * 3],
                    "price": np.arange(33) + 40.0,
                    "known_at": pd.Timestamp("2023-01-01"),
                    "meter": np.arange(33) + base_value * 10,
                    "footprint": base_value / 10,
                    "region": name + "-region",
                }
            )
            for name, base_value in (("b", 200), ("a", 100))
        ],
        ignore_index=True,
    )


def _run(data, model):
    return run(
        data,
        {"masked": model},
        horizon=3,
        windows=1,
        known=("price",),
        past=("meter",),
        static=("footprint",),
        categorical=("region",),
        level=None,
        ensemble=False,
        select=False,
    )


def test_runner_feature_roles_are_aligned():
    _run(_sales(), masked_tabular(_Probe(1), lags=(1,), calendar=False))
    design, labels, inputs = _Probe.calls[-1]
    assert len(labels) == 2 * 29
    for row, label in zip(design, labels, strict=True):
        item = int(label // 100)
        target = label % 100
        lead = row[1]
        expected = [
            label - 1 if lead == 1 else np.nan,
            lead,
            label - lead,
            item * 1000 + target - lead,
            10 * item,
            item == 1,
            item == 2,
            target + 40,
        ]
        np.testing.assert_array_equal(row, expected)
    np.testing.assert_array_equal(inputs[:, 2], [129] * 3 + [229] * 3)
    np.testing.assert_array_equal(inputs[:, 3], [1029] * 3 + [2029] * 3)
    np.testing.assert_array_equal(inputs[:, -1], [70, 71, 72] * 2)
    np.testing.assert_array_equal(inputs[::3, 0], [129, 229])


def test_default_forest_is_repeatable_and_holdout_targets_are_hidden():
    data = _sales()
    model = masked_tabular(seed=np.int64(12))
    result = _run(data, model)
    altered = data.copy()
    altered.loc[altered.ds >= "2024-01-28", "y"] += 5000
    changed = _run(altered, model)
    np.testing.assert_array_equal(
        changed.backtest.prediction, result.backtest.prediction
    )
    assert not changed.backtest.actual.equals(result.backtest.actual)
    assert len(result.future) == 6
    assert np.isfinite(result.future.prediction).all()


def test_late_releases_use_bridge_as_context():
    data = _sales()
    data["available_at"] = data.ds + pd.Timedelta(2, "D")
    result = _run(data, masked_tabular(_Probe(1), lags=(1,), calendar=False))
    _, _, inputs = _Probe.calls[-1]
    np.testing.assert_array_equal(inputs[:, 1], [1, 2, 3, 4, 5] * 2)
    np.testing.assert_array_equal(inputs[:, 2], [127] * 5 + [227] * 5)
    np.testing.assert_array_equal(inputs[:, 3], [1027] * 5 + [2027] * 5)
    np.testing.assert_array_equal(result.future.prediction, [3, 4, 5] * 2)


@pytest.mark.parametrize(
    "options,error",
    [
        (dict(lags=()), ValueError),
        (dict(lags=(1, 1)), ValueError),
        (dict(lags=(2**63,)), ValueError),
        (dict(seed=-1), ValueError),
        (dict(seed=True), ValueError),
        (dict(seed=np.timedelta64(1, "ns")), ValueError),
        (dict(seed=2**32), ValueError),
        (dict(seed=1.5), ValueError),
        (dict(calendar="no"), TypeError),
        (dict(latest=1), TypeError),
        (dict(estimator=linear_model.LogisticRegression()), TypeError),
    ],
)
def test_bad_settings(options, error):
    with pytest.raises(error):
        masked_tabular(**options)


def test_requires_a_target_after_the_origin():
    history, future = _frames(count=1)
    with pytest.raises(ValueError, match="at least two"):
        masked_tabular()(history, future, freq="D")


def test_price_announced_too_late_for_early_simulated_origins():
    data = _sales()
    data.loc[data.ds < "2024-01-10", "known_at"] = pd.Timestamp("2024-01-10")
    _run(data, masked_tabular(_Probe(1), lags=(1,), calendar=False))
    for design, labels, _ in _Probe.calls[-2:]:
        assert np.all(labels % 100 >= 9)
        np.testing.assert_array_equal(design[:, -1], labels % 100 + 40)


def test_unknown_price_is_refused_for_holdout():
    data = _sales()
    data.loc[data.ds == "2024-01-29", "known_at"] = pd.Timestamp("2024-01-28")
    with pytest.raises(ValueError, match="known|published|available"):
        _run(data, masked_tabular())


def test_series_that_start_later_keep_all_their_rows():
    """A series on its own learns the same as next to an even one."""
    history, future = _frames(count=12)
    short = history.assign(unique_id="short").iloc[4:]
    model = masked_tabular(_Seen(), lags=(1, 2))
    both = pd.concat([history, short], ignore_index=True)
    grid = pd.concat(
        [future, future.assign(unique_id="short")], ignore_index=True
    )
    rows = model(both, grid, freq="D")
    assert len(rows) == len(grid)
    # Each date after the first of a series gives one example.
    assert rows["prediction"].eq(11 + 7).all()


def test_max_samples_limits_the_training_rows():
    history, future = _frames(count=12)
    model = masked_tabular(_Seen(), lags=(1, 2), max_samples=5)
    assert model(history, future, freq="D")["prediction"].eq(5).all()
    with pytest.raises(ValueError, match="max_samples"):
        masked_tabular(max_samples=0)


class _Seen(base.RegressorMixin, base.BaseEstimator):
    """Predicts how many rows it was trained on."""

    def fit(self, design, targets):
        """Counts the rows."""
        assert len(design) == len(targets)
        self.rows_ = len(targets)
        return self

    def predict(self, design):
        """Repeats the count."""
        return np.full(len(design), float(self.rows_))
