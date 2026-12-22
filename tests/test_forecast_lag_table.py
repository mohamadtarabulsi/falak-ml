# SPDX-License-Identifier: SUL-1.0
"""Check one table with own, regional, whole-panel and matching lags."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import LagGroup
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.lag_group import grouped_lag_features
from falak_ml.forecast.lags import lag_features
from falak_ml.forecast.partitioned import partitioned_lag_features

_KEYS = ["unique_id", "ds"]
_WEEK = {1: [lt.RollingMean(3)]}
_GROUPS = [
    LagGroup(_WEEK, groupby=["region"]),
    LagGroup({2: [lt.Lag(1), lt.RollingStd(3)]}, groupby=(), time_agg="sum"),
    LagGroup({1: [lt.RollingMean(6, 2)]}, partition_by=["promo"]),
    LagGroup(_WEEK, groupby=["region"], partition_by=["promo"]),
    LagGroup({1: [lt.ExpandingMax()]}),
]


def _sales(starts=(0, 0, 0, 0), days=16):
    """Shuffled integer IDs whose text order differs from their value."""
    rng = np.random.default_rng(6)
    dates = pd.date_range("2024-05-01", periods=days)
    parts = [
        pd.DataFrame(
            {
                "unique_id": key,
                "region": key % 2,
                "ds": dates[start:],
                "promo": rng.choice(["yes", "no"], days - start),
                "y": rng.normal(size=days - start) + key,
            }
        )
        for key, start in zip((2, 10, 9, 1), starts)
    ]
    data = pd.concat(parts)
    delay = pd.to_timedelta(rng.choice([1, 1, 1, 3], len(data)), unit="D")
    data["available_at"] = data["ds"] + delay - pd.Timedelta(1, unit="h")
    data["known_at"] = dates[0] - pd.Timedelta(1, unit="D")
    return data.sample(frac=1, random_state=2)


def _merged(data, own, origin=None):
    """Builds the same table from one call and one merge per pool."""
    late = {"origin": origin}
    calls = [
        grouped_lag_features(
            data, groupby=["region"], lag_transforms=_WEEK, **late
        ),
        grouped_lag_features(
            data,
            lag_transforms=_GROUPS[1].lag_transforms,
            time_agg="sum",
            **late,
        ),
        partitioned_lag_features(
            data,
            partition_by=["promo"],
            lag_transforms=_GROUPS[2].lag_transforms,
        ),
        partitioned_lag_features(
            data,
            partition_by=["promo"],
            groupby=["region"],
            lag_transforms=_WEEK,
        ),
        lag_features(
            data, lags=(), lag_transforms=_GROUPS[4].lag_transforms, **late
        ),
    ]
    for part in calls:
        own = own.merge(part, how="left", on=_KEYS, validate="one_to_one")
    return own


@pytest.mark.parametrize("origin", [None, "2024-05-09"])
@pytest.mark.parametrize("starts", [(0, 0, 0, 0), (0, 3, 11, 15)])
@pytest.mark.parametrize("order", [True, False])
def test_one_call_equals_a_merge_per_group(starts, origin, order):
    data = _sales(starts)
    if order:
        data = data.sort_values(_KEYS)
    before = data.copy()
    options = dict(lags=(1, 4), lag_transforms=_WEEK, origin=origin)
    table = lag_features(data, groups=_GROUPS, **options)
    own = lag_features(data, **options)
    assert table.columns[: own.shape[1]].tolist() == own.columns.tolist()
    assert table.shape[1] == own.shape[1] + 6
    assert table["global_lag1_time_aggsum"].notna().any()
    pd.testing.assert_frame_equal(table, _merged(data, own, origin))
    pd.testing.assert_frame_equal(data, before)


def test_the_next_row_matches_its_labels_once_they_are_given():
    data = _sales().sort_values(_KEYS)
    name = "partition_by_promo_rolling_mean_lag1_window_size6_min_samples2"
    after = data["ds"].max() + pd.Timedelta(1, unit="D")
    table = lag_features(data, groups=_GROUPS[2:3])
    assert table.loc[table["ds"] == after, name].isna().all()
    assert table.loc[table["ds"] == after, "lag1"].notna().any()
    plan = data.groupby("unique_id").head(2).assign(y=np.nan)
    plan["ds"] = [after, after + pd.Timedelta(1, unit="D")] * 4
    plan["available_at"] = pd.NaT
    both = lag_features(pd.concat([data, plan]), groups=_GROUPS[2:3])
    assert both["ds"].max() == after
    assert both.loc[both["ds"] == after, name].notna().any()
    pd.testing.assert_frame_equal(
        both[both["ds"] < after].reset_index(drop=True),
        table[table["ds"] < after].reset_index(drop=True),
    )


def test_groups_can_stand_alone_and_count_steps():
    data = _sales().drop(columns=["available_at", "known_at"])
    days = data.assign(ds=(data["ds"] - data["ds"].min()).dt.days)
    options = dict(lags=(), groups=_GROUPS[:2])
    dated = lag_features(data, **options)
    table = lag_features(days, freq=1, **options)
    assert len(table) == 4 * 17
    assert table["ds"].max() == 16
    pd.testing.assert_frame_equal(
        table.drop(columns="ds"), dated.drop(columns="ds")
    )
    alone = data[data["unique_id"] == 9].drop(columns="unique_id")
    single = lag_features(alone, groups=_GROUPS[:2], lags=(1,))
    assert single["unique_id"].unique().tolist() == ["series"]


def test_groups_need_no_publication_date():
    data = _sales()
    known = lag_features(data, groups=_GROUPS[2:3])
    plain = lag_features(data.drop(columns="known_at"), groups=_GROUPS[2:3])
    names = known.columns.intersection(plain.columns)
    pd.testing.assert_frame_equal(plain[names], known[names])


def test_clashes_and_wrong_plans_are_refused():
    data = _sales()
    with pytest.raises(ValueError, match="Duplicate lag feature groupby_reg"):
        lag_features(data, groups=[_GROUPS[0], _GROUPS[0]])
    with pytest.raises(ValueError, match="Duplicate lag feature rolling"):
        lag_features(
            data, lags=(), lag_transforms=_WEEK, groups=[LagGroup(_WEEK)]
        )
    for groups in (_WEEK, [_WEEK], _GROUPS[0]):
        with pytest.raises(ValueError, match="sequence of LagGroup"):
            lag_features(data, groups=groups)
    with pytest.raises(ValueError, match="no column 'area'"):
        lag_features(data, groups=[LagGroup(_WEEK, groupby=["area"])])
