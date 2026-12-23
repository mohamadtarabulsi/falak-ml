# SPDX-License-Identifier: SUL-1.0
"""End-to-end checks for regressions with date-varying group membership."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml.forecast import grouped_regression as grouped
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast import scores

_DATE = pd.date_range("2025-01-01", periods=12, unit="ns")
_LOCAL = grouped.LagGroup({1: [lt.Lag(1)]})
_PROMO = grouped.LagGroup(
    {1: [lt.RollingMean(4, min_samples=1)]}, partition_by=["promo"]
)
_REGION = grouped.LagGroup(
    {1: [lt.Lag(1)]}, groupby=["region"], time_agg="mean"
)


class Echo(base.BaseEstimator):
    """Report the chosen input for an exact point-in-time reference test."""

    def __init__(self, column=0):
        self.column = column

    def fit(self, features, labels):
        """Check the learner receives only finite examples."""
        assert len(features) == len(labels)
        assert np.isfinite(features).all() and np.isfinite(labels).all()
        return self

    def predict(self, features):
        """Expose a single feature from the current decision."""
        return features[:, self.column]


def _panel():
    index = np.arange(len(_DATE))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "ds": _DATE,
                    "unique_id": number,
                    "y": index + number * 10,
                    "promo": np.where(index % 2, "sale", "standard"),
                    "region": "north" if number < 2 else "south",
                    "price": 2 * index + number,
                    "known_at": _DATE - pd.Timedelta(5, "D"),
                }
            )
            for number in range(3)
        ],
        ignore_index=True,
    )


def _history():
    data = _panel()
    return data[data.ds < _DATE[10]]


def _future():
    data = _panel()
    return data[data.ds >= _DATE[10]].drop(columns=["region", "y"])


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (0, [7, 8, 17, 18, 27, 28]),
        (1, [9, 9, 19, 19, 29, 29]),
        (2, [14, 14, 14, 14, 29, 29]),
        (3, [54, 57, 54, 57, 54, 57]),
    ],
)
def test_simultaneous_scopes_and_target_date_matching(column, expected):
    """Direct leads see the same window but use different matching keys."""
    pooled = grouped.LagGroup(
        {1: [lt.RollingSum(2, min_samples=1)]},
        partition_by=["promo"],
        groupby=(),
        time_agg="sum",
    )
    model = grouped.fit_grouped_regression(
        _history().sample(frac=1, random_state=1),
        groups=[_PROMO, _LOCAL, _REGION, pooled],
        horizon=2,
        estimator=Echo(column),
    )
    frame = model.predict(future=_future().iloc[::-1])
    assert model.training_rows == {1: 24, 2: 24}
    assert frame.prediction.tolist() == expected
    assert frame.reference.tolist() == [9, 9, 19, 19, 29, 29]
    assert frame.origin.eq(_DATE[10]).all()
    assert frame.horizon.tolist() == [1, 2] * 3
    assert len(model.feature_names[1]) == 4


def test_partitioned_lag_and_known_numeric_input():
    """Never take a direct lead's own previous actual as a regressor."""
    scoped = grouped.LagGroup(
        {1: [lt.Lag(1)]},
        partition_by=["promo"],
        groupby=["region"],
        time_agg="mean",
    )
    rows = _panel()
    result = grouped.grouped_backtest(
        rows,
        groups=[scoped],
        windows=2,
        step=1,
        horizon=2,
        estimator=Echo(1),
        known=["price"],
        missing="indicator",
    )
    assert result.prediction.tolist() == [
        0,
        13,
        0,
        13,
        0,
        28,
        0,
        14,
        0,
        14,
        0,
        29,
    ]
    assert result.actual.tolist() == [
        9,
        10,
        19,
        20,
        29,
        30,
        10,
        11,
        20,
        21,
        30,
        31,
    ]
    assert scores(result, direction=True).n.item() == 12
    repeat = grouped.fit_grouped_regression(
        _history(),
        groups=[scoped],
        known=["price"],
        estimator=Echo(),
        missing="indicator",
        horizon=2,
    )
    assert repeat.predict(future=_future()).prediction.tolist() == [
        20,
        22,
        21,
        23,
        22,
        24,
    ]


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
def test_delayed_outcomes_never_enter_training_or_predictions(strategy):
    data = _history()
    data["available_at"] = data.ds
    late = data.ds == _DATE[9]
    data.loc[late, "available_at"] = _DATE[10]

    def fit(history):
        return grouped.fit_grouped_regression(
            history,
            horizon=2,
            strategy=strategy,
            groups=[_LOCAL, _PROMO, _REGION],
            missing="indicator",
        )

    original = fit(data)
    data.loc[late, "y"] = 100000000
    changed = fit(data)
    actual = original.predict(future=_future())
    pd.testing.assert_frame_equal(actual, changed.predict(future=_future()))
    assert original.training_rows[1] == 27
    assert actual.reference.tolist() == [8, 8, 18, 18, 28, 28]


def test_recursive_prediction_uses_only_already_simulated_responses():
    model = grouped.fit_grouped_regression(
        _history(), groups=[_REGION], strategy="recursive", estimator=Echo()
    )
    assert model.predict(3).prediction.tolist() == [14] * 6 + [29] * 3
    rows = _history()
    rows.loc[rows.ds == _DATE[9], "known_at"] = _DATE[10]
    mask = grouped.fit_grouped_regression(
        rows,
        groups=[_PROMO],
        strategy="recursive",
        estimator=Echo(1),
        missing="indicator",
    )
    # Even a nonmatching unknown label can change group membership.
    assert mask.predict(2, future=_future()).prediction.tolist() == [1] * 6


def test_update_transfer_and_dates():
    model = grouped.fit_grouped_regression(
        _history(), groups=[_REGION, _PROMO], estimator=Echo()
    )
    new = _panel()
    day = new[new.ds == _DATE[10]].drop(columns="region")
    with pytest.raises(ValueError, match="all fitted IDs"):
        model.update(day.iloc[1:])
    with pytest.raises(ValueError, match="static"):
        model.update(day.assign(region="west"))
    assert model.origin == _DATE[10]
    assert model.update(day) is model
    pd.testing.assert_frame_equal(
        model.make_future_dataframe(),
        pd.DataFrame({"unique_id": ["0", "1", "2"], "ds": [_DATE[11]] * 3}),
    )
    future = _future()
    result = model.predict(future=future[future.ds == _DATE[11]])
    assert result.prediction.tolist() == [15, 15, 30]
    switched = model.transfer(new[new.unique_id == 2].assign(unique_id="x"))
    assert switched.origin == _DATE[11] + pd.Timedelta(1, "D")
    assert model.origin == _DATE[11]
    assert (
        switched.predict(
            future=switched.make_future_dataframe().assign(
                promo="sale", known_at=_DATE[8]
            )
        ).prediction.item()
        == 31
    )
    with pytest.raises(ValueError, match="precedes"):
        model.transfer(new[new.ds < _DATE[8]])


def test_update_accepts_a_new_batch_of_unreleased_labels():
    model = grouped.fit_grouped_regression(
        _history(), groups=[_LOCAL], estimator=Echo(), missing="indicator"
    )
    rows = _panel()
    model.update(rows[rows.ds == _DATE[10]].assign(available_at=_DATE[11]))
    result = model.predict()
    assert result.prediction.tolist() == [0] * 3
    assert result.reference.tolist() == [9, 19, 29]


def test_invalid_inputs_and_unseen_categories():
    reg = grouped.fit_grouped_regression(_history(), groups=[_PROMO], horizon=2)
    future = _future()
    with pytest.raises(ValueError, match="before origin"):
        reg.predict(future=future.assign(known_at=_DATE[10]))
    with pytest.raises(ValueError, match="No row for "):
        reg.predict(future=future.iloc[1:])
    with pytest.raises(ValueError, match="blank"):
        reg.predict(future=future.assign(y=1))
    with pytest.raises(ValueError, match="need the inputs .'promo'"):
        reg.predict()
    with pytest.raises(ValueError, match="Unavailable"):
        reg.predict(future=future.assign(promo="new"))
    with pytest.raises(ValueError, match="past its horizon"):
        reg.predict(3)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"groups": []}, "nonempty"),
        ({"groups": [_LOCAL] * 2}, "Duplicate feature"),
        ({"groups": [_REGION], "known": ["region"]}, "cannot also vary"),
        ({"groups": [_LOCAL], "missing": "ignore"}, "missing"),
        ({"groups": [_LOCAL], "strategy": "other"}, "strategy"),
        ({"groups": [grouped.LagGroup({1: [lt.Lag(99)]})]}, "No released"),
    ],
)
def test_configuration_errors(options, message):
    with pytest.raises(ValueError, match=message):
        grouped.fit_grouped_regression(_panel(), **options)


def test_reject_invalid_groups_and_short_panels():
    with pytest.raises(ValueError, match="time_agg"):
        grouped.LagGroup({1: [lt.Lag(1)]}, time_agg="mean")
    with pytest.raises(ValueError, match="distinct"):
        grouped.LagGroup({1: [lt.Lag(1)]}, partition_by="price")
    with pytest.raises(ValueError, match="lag_transforms"):
        grouped.LagGroup({})
    with pytest.raises(ValueError, match="windows"):
        grouped.grouped_backtest(
            _panel(), groups=[_LOCAL], horizon=2, windows=6
        )
    with pytest.raises(ValueError, match="released label"):
        grouped.fit_grouped_regression(
            _history().assign(available_at=_DATE[11]), groups=[_LOCAL]
        )
    with pytest.raises(ValueError, match="complete historical"):
        grouped.fit_grouped_regression(
            _history().assign(y=lambda x: x.y.where(x.ds < _DATE[9])),
            groups=[_LOCAL],
        )
