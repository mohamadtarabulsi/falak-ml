# SPDX-License-Identifier: SUL-1.0
"""Check dynamic membership against explicit calendar windows."""

import operator

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.partitioned import partitioned_lag_features


def _events():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=7, unit="ns"),
            "y": [1, 2, 3, 4, 5, 6, None],
            "state": list("abbaaba"),
            "known_at": "2024-12-01",
        }
    )


def _features(data, *transforms, **kwargs):
    return partitioned_lag_features(
        data,
        partition_by=["state"],
        lag_transforms={1: transforms},
        **kwargs,
    ).iloc[:, 2:]


def test_missing_dates_still_count_in_the_parent_calendar():
    values = _features(
        _events(),
        lt.RollingMean(3),
        lt.Lag(1),
        lt.ExpandingStd(),
        lt.ExponentiallyWeightedMean(0.5),
        lt.SeasonalRollingMin(2, 2),
        lt.RollingMean(3, min_samples=2),
        lt.ExpandingMax(),
        lt.Offset(lt.RollingSum(2), 1),
        lt.Combine(lt.Lag(2), lt.Lag(3), operator.sub),
        lt.Lag(10**20),
    )
    assert (
        values.columns[0] == "partition_by_state_rolling_mean_lag1_window_size3"
    )
    np.testing.assert_allclose(
        values.iloc[-1],
        [4.5, np.nan, np.std([1, 4, 5], ddof=1), 3.75, 4, 4.5, 5, 9, 1, np.nan],
    )
    np.testing.assert_allclose(
        values.iloc[3],
        [1, np.nan, np.nan, 1, 1, np.nan, 1, 1, np.nan, np.nan],
    )
    np.testing.assert_allclose(values.iloc[0], np.nan)


def test_keys_match_exactly_and_inputs_are_immutable():
    data = (
        _events()
        .assign(
            code=[2**55 + 1, 0, 0, 2**55, 2**55 + 1, 0, 2**55 + 1],
            event=True,
        )
        .sample(frac=1, random_state=17)
    )
    original = data.copy()
    result = partitioned_lag_features(
        data,
        partition_by=["event", "state", "code"],
        lag_transforms={1: [lt.ExpandingSum()]},
    )
    assert result.ds.is_monotonic_increasing
    assert result.iloc[-1, -1] == 6
    pd.testing.assert_frame_equal(data, original)


def test_decision_precedes_exact_release_and_excludes_unobserved_labels():
    data = _events().assign(known_at=pd.Timestamp("2024-12-01").as_unit("ns"))
    data.loc[6, "known_at"] = data.loc[5, "ds"]
    # At lead two the decision is at date six, exactly on the key release.
    assert np.isnan(_features(data, lt.Lag(2), lead=2).iloc[-1, 0])
    data.loc[6, "known_at"] -= pd.Timedelta(1, "ns")
    assert _features(data, lt.Lag(2), lead=2).iloc[-1, 0] == 5
    data.loc[5, "state"] = "a"
    assert np.isnan(_features(data, lt.ExpandingMax(), lead=2).iloc[-1, 0])
    data = pd.concat(
        [data, data.iloc[[-1]].assign(ds=pd.Timestamp("2025-01-08"))]
    )
    assert np.isnan(_features(data, lt.ExpandingMax()).iloc[-1, 0])
    assert _features(data, lt.Lag(3), lead=2).iloc[-1, 0] == 5


def test_hidden_membership_cannot_reveal_even_a_nonmatch():
    data = _events().assign(known_at=pd.Timestamp("2024-12-01"))
    data.loc[5, "known_at"] = data.loc[6, "ds"]
    checks = [lt.ExpandingSum(), lt.RollingMax(2), lt.Lag(2)]
    hidden = _features(data, *checks)
    np.testing.assert_allclose(hidden.iloc[-1], [np.nan, np.nan, 5])
    changed = data.copy()
    changed.loc[5, ["state", "y"]] = ["a", 1e34]
    pd.testing.assert_frame_equal(hidden, _features(changed, *checks))


def test_delayed_nonmatch_does_not_hide_released_inputs():
    data = _events()
    data["available_at"] = data.ds
    data.loc[5, "available_at"] = data.loc[6, "ds"]
    assert _features(data, lt.ExpandingSum()).iloc[-1, 0] == 10
    data.loc[4, "available_at"] = data.loc[6, "ds"]
    assert np.isnan(_features(data, lt.ExpandingSum()).iloc[-1, 0])
    data.loc[4, "available_at"] -= pd.Timedelta(1, "ns")
    assert _features(data, lt.ExpandingSum()).iloc[-1, 0] == 10


def test_expired_hidden_key_cannot_influence_running_arithmetic():
    data = _events().assign(state="x", known_at=pd.Timestamp("2024-12-01"))
    data.loc[2, "known_at"] = data.loc[6, "ds"]
    data.loc[2, "y"] = 1e250
    checks = [lt.RollingMean(2), lt.RollingStd(2), lt.RollingSum(2)]
    expected = _features(data, *checks)
    data.loc[2, "state"] = "other"
    pd.testing.assert_frame_equal(expected, _features(data, *checks))


def test_expired_unpublished_targets_do_not_perturb_later_windows():
    data = _events().assign(state="x")
    data["available_at"] = data.ds
    data.loc[2, "available_at"] = data.loc[6, "ds"]
    checks = [lt.RollingMean(2), lt.RollingStd(2), lt.RollingSum(2)]
    expected = _features(data, *checks)
    data.loc[2, "y"] = 1e250
    pd.testing.assert_frame_equal(expected, _features(data, *checks))


def test_raw_and_aggregated_windows_count_different_samples():
    first = _events().assign(unique_id="a", region="east")
    second = first.assign(unique_id="b", y=first.y * 10)
    third = first.assign(unique_id="c", y=first.y * 100, region="west")
    data = pd.concat([first, second, third])
    raw = _features(data, lt.RollingMean(3), groupby=["region"])
    assert raw.columns[0].startswith("groupby_region_partition_by_")
    np.testing.assert_allclose(raw.iloc[[6, 13, 20], 0], [24.75, 24.75, np.nan])
    pooled = _features(
        data,
        lt.RollingMean(3),
        lt.RollingMean(3, 2),
        lt.Lag(2),
        lt.ExponentiallyWeightedMean(0.5),
        groupby=(),
        time_agg="sum",
    )
    assert pooled.columns[0].startswith("global_partition_by_")
    assert pooled.columns[0].endswith("_time_aggsum")
    np.testing.assert_allclose(
        pooled.iloc[6], [np.nan, 4.5 * 111, 5 * 111, 3.75 * 111]
    )


@pytest.mark.parametrize(
    "time_agg", [None, "mean", "max", "count", "sum", "min"]
)
def test_pooled_randomized_calendar_oracle(time_agg):
    """Compare grouped results against literal row selection per query."""
    rng = np.random.default_rng(127)
    n, size = 4, 15
    tick = np.tile(np.arange(size), n)
    dates = pd.date_range("2024-12-01", periods=size, freq="h")
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(list("abcd"), size),
            "ds": dates[tick],
            "known_at": dates[tick] - pd.Timedelta(6, "h"),
            "available_at": dates[tick]
            + pd.to_timedelta(rng.integers(0, 3, n * size), unit="h"),
            "y": rng.normal(size=n * size),
            "state": rng.integers(0, 3, n * size),
        }
    )
    output = partitioned_lag_features(
        data.sample(frac=1, random_state=120),
        partition_by=["state"],
        lag_transforms={
            2: [
                lt.SeasonalRollingMax(3, 4, 1),
                lt.RollingQuantile(0.33, 5, 2),
                lt.SeasonalExpandingMean(2),
            ]
        },
        groupby=(),
        time_agg=time_agg,
        lead=2,
        freq="h",
    )
    expected = np.full((n * size, 3), np.nan)
    for index, row in data.iterrows():
        end = tick[index] - 2
        for col, (period, width, minimum) in enumerate(
            [(3, 4, 1), (1, 5, 2), (2, size, 1)]
        ):
            subset = data.loc[
                (data.state == row.state)
                & np.isin(tick, end - period * np.arange(width))
            ]
            if (subset.available_at >= dates[tick[index] - 1]).any():
                continue
            values = (
                subset.y
                if not time_agg
                else subset.groupby("ds").y.agg(time_agg)
            )
            if len(values) >= minimum:
                expected[index, col] = (
                    values.max(),
                    values.quantile(0.33),
                    values.mean(),
                )[col]
    np.testing.assert_allclose(output.iloc[:, 2:], expected, atol=1e-12)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"partition_by": "state"}, "distinct"),
        ({"partition_by": []}, "distinct"),
        ({"partition_by": ["state"] * 2}, "distinct"),
        ({"partition_by": ["missing"]}, "distinct.*no column 'missing'"),
        ({"groupby": ["state"], "time_agg": "mean"}, "static"),
        ({"groupby": ()}, "time_agg"),
        ({"time_agg": "median"}, "time_agg"),
        ({"lag_transforms": None}, "nonempty"),
        ({"lead": 0}, "positive"),
    ],
)
def test_invalid_arguments(changes, match):
    options = {"partition_by": ["state"], "lag_transforms": {1: [lt.Lag(1)]}}
    with pytest.raises(ValueError, match=match):
        partitioned_lag_features(_events(), **{**options, **changes})


@pytest.mark.parametrize(
    "value", [" ", np.inf, None, pd.Timestamp("2025-01-01")]
)
def test_invalid_labels(value):
    with pytest.raises(ValueError, match="labels"):
        _features(_events().assign(state=value), lt.Lag(1))


def test_overlap_is_rejected():
    with pytest.raises(ValueError, match="disjoint"):
        _features(
            _events().assign(state="x"), lt.RollingMean(2), groupby=["state"]
        )
