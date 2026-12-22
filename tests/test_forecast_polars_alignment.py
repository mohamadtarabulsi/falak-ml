# SPDX-License-Identifier: SUL-1.0
"""Polars alignment must preserve complete keys and strict release times."""

import numpy as np
import pytest

from falak_ml import forecast
from falak_ml.forecast import polars_alignment

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")


def _panel():
    """Build unequal histories whose IDs sort differently as strings."""
    rng = np.random.default_rng(13)
    return pl.DataFrame(
        [
            (str(key), date, 100 * key + date)
            for key, start in enumerate(rng.integers(0, 16, 35))
            for date in range(start, 20)
        ],
        schema=["unique_id", "ds", "y"],
        orient="row",
    ).cast({"ds": pl.Int64})


def test_order_matches_full_sort():
    """Cover interleaving, contiguous runs, ties, and unsorted dates."""
    data = _panel()
    sorted_data = data.sort("unique_id", "ds")
    for frame in [
        data,
        data.sort("ds"),
        data.sort("unique_id", "ds", descending=[False, True]),
        data.reverse(),
        data.sample(fraction=1, shuffle=True, seed=42),
        sorted_data,
    ]:
        actual = polars_alignment.ordered(frame)
        testing.assert_frame_equal(actual, sorted_data)


def test_feature_slots_follow_each_numbered_series():
    """One empty row ends each series, whose number stands for its ID."""
    frame = _panel().sort("unique_id", "ds").rename({"ds": "step"})
    ids = frame["unique_id"].unique().sort()
    slots = pl.DataFrame({"unique_id": ids}).with_columns(
        step=pl.lit(20, pl.Int64), y=pl.lit(None, pl.Int64)
    )
    expected = pl.concat([frame, slots]).sort("unique_id", "step")
    actual = polars_alignment.with_slot(frame, 20)
    assert actual["unique_id"].dtype == pl.UInt32
    named = actual.with_columns(ids.gather(actual["unique_id"]))
    testing.assert_frame_equal(named, expected, check_column_order=False)
    testing.assert_series_equal(polars_alignment.series_names(frame), ids)


def test_text_ids_return_by_series_number():
    """A series that starts later must not lend its ID to another one."""
    rows = pl.DataFrame({"unique_id": [0, 1, 1], "step": [5, 4, 5]})
    rows = rows.cast({"unique_id": pl.UInt32}).with_columns(lag1=2.0)
    ids = pl.Series("unique_id", ["late", "long"])
    table = polars_alignment.FeatureTable(rows, ids)
    assert table.at(4).rows() == [("long", 2.0)]
    assert table.at(5)["unique_id"].to_list() == ["late", "long"]


def _training(rows, frame, selected, origin, lead, max_history, required=()):
    """Join numbered features to targets, as a fit does for each lead."""
    ids = polars_alignment.series_names(frame)
    numbers = ids.search_sorted(rows["unique_id"]).cast(pl.UInt32)
    table = rows.with_columns(numbers.alias("unique_id"))
    features = polars_alignment.FeatureTable(table, ids)
    pairs = polars_alignment.pairs(
        features, frame, origin, max_history, required
    )
    return polars_alignment.training(
        table.clone(), frame, selected, pairs.lead(lead)
    )


@pytest.mark.parametrize("lead", [1, 2, 6])
@pytest.mark.parametrize("max_history", [None, 8])
def test_training_matches_keyed_join(lead, max_history):
    """Match an explicit target join with late starts, delays, and cutoffs."""
    frame = (
        _panel()
        .sort("unique_id", "ds")
        .with_columns(step=pl.col("ds"), release=pl.col("ds") + 2)
    )
    origin = 18
    start = 0 if max_history is None else origin - max_history
    features = frame.select("unique_id", "step", feature="ds")
    expected = (
        features.filter(pl.col("step") >= start)
        .join(
            frame.drop("ds").with_columns(step=pl.col("step") - lead + 1),
            on=["unique_id", "step"],
            how="inner",
        )
        .filter(pl.col("release") <= origin)
        .sort("unique_id", "step")
    )
    args = (frame, ["y", "release"], origin, lead, max_history)
    testing.assert_frame_equal(_training(features, *args), expected)
    invalid = features.with_columns(pl.col("step").reverse())
    with pytest.raises(ValueError, match="misaligned"):
        _training(invalid, *args)


@pytest.mark.parametrize("lead", [1, 3])
def test_training_leaves_out_rows_with_missing_features(lead):
    """Drop such rows together with late labels, and keep the pairs."""
    frame = (
        _panel()
        .sort("unique_id", "ds")
        .with_columns(step=pl.col("ds"), release=pl.col("ds") + 2)
    )
    value = pl.col("y").cast(pl.Float64)
    features = frame.select(
        "unique_id",
        "step",
        used=pl.when(pl.col("y") % 3 > 0).then(value),
        other=pl.when(pl.col("y") % 5 > 0).then(value),
    )
    args = (features, frame, ["y", "release"], 18, lead, None)
    actual = _training(*args, ("used", "later"))
    expected = _training(*args).drop_nulls("used")
    assert actual.height < _training(*args).height
    assert actual["other"].null_count()
    testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("steps", [[1, 1, 3], [1, 2], [1, 3]])
def test_common_end_rejects_duplicates_gaps_and_early_stops(steps):
    """Missing and duplicated rows cannot cancel one another out."""
    with pytest.raises(ValueError, match="one row"):
        polars_alignment.common_end(
            pl.Series(["a"] * len(steps)),
            pl.Series(steps),
            pl.Series([True] * len(steps)),
            4,
        )


@pytest.mark.parametrize("second", [[1, 2], [2]])
def test_common_end_requires_each_series_through_cutoff(second):
    """A late start or missing label cannot pass the shared cutoff."""
    with pytest.raises(ValueError, match="common end"):
        polars_alignment.common_end(
            pl.Series(["a"] * 3 + ["b"] * len(second)),
            pl.Series([0, 1, 2] + second),
            pl.Series([True, True, False] + [False] * len(second)),
            3,
        )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_reusable_design_checks_both_feature_and_label_releases(strategy):
    """Verify lag, known covariate, and weight alignment against raw rows."""
    data = _panel().with_columns(
        known_at=pl.col("ds") - 4 * (pl.col("ds") % 3 != 1).cast(pl.Int64),
        promo=pl.col("ds") % 2,
        weight=pl.col("y") + 1,
        available_at=pl.col("ds") + (pl.col("ds") % 5 == 2).cast(pl.Int64),
    )
    result = forecast.preprocess_polars(
        data,
        horizon=[1, 3],
        strategy=strategy,
        freq=1,
        known=("promo",),
        max_history=12,
        sample_weight="weight",
        lags=(1, 2),
    ).to_frame()
    expected = []
    for key, rows in data.partition_by("unique_id", as_dict=True).items():
        records = {row["ds"]: row for row in rows.to_dicts()}
        for target, row in records.items():
            for lead in [1, 3]:
                origin = target - lead + 1
                if (
                    origin - 2 < max(8, min(records))
                    or row["known_at"] >= origin
                    or records[origin - 1]["available_at"] >= origin
                ):
                    continue
                expected.append(
                    (
                        key[0],
                        target,
                        origin,
                        lead,
                        row["y"],
                        records[origin - 1]["y"],
                        records[origin - 2]["y"],
                        row["promo"],
                        row["weight"],
                    )
                )
    assert sorted(result.rows()) == sorted(expected)


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
@pytest.mark.parametrize("scale", [False, True])
def test_short_histories_are_named(strategy, scale):
    """Say which series and feature a forecast lacks, and from which date."""
    ages = {"a": 0, "b": 30, "c": 50}
    data = pl.concat(
        pl.DataFrame(
            {
                "unique_id": name,
                "ds": range(start, 60),
                "y": [float(day * day % 7) for day in range(start, 60)],
            }
        )
        for name, start in ages.items()
    )
    options = {"freq": 1, "strategy": strategy, "scale": scale}
    options |= {"horizon": 2, "lags": (1, 7), "step": 4}
    for windows, message in {
        2: "c has no lag7 for the forecast from 54",
        4: "c has no observations for the forecast from 46",
        7: "c has no observations for the forecast from 34, and 1 more",
        9: "b has no observations for the forecast from 26, and 1 more",
    }.items():
        with pytest.raises(ValueError, match=f"history for.*{message}"):
            forecast.polars_run(data, windows=windows, **options)
    assert forecast.polars_run(data, windows=1, **options).future.height == 6


def test_late_values_are_named():
    """A delayed series lacks the lags that fall into its delay."""
    data = pl.DataFrame(
        {"unique_id": ["a", "b"] * 40, "ds": sorted([*range(40)] * 2)}
    ).with_columns(
        y=pl.col("ds") % 5 + 0.0,
        available_at=pl.col("ds") + 5 * (pl.col("unique_id") == "b"),
    )
    with pytest.raises(ValueError, match="b has no lag1 .* from 40.*delay"):
        forecast.fit_polars(data, horizon=1, freq=1, lags=(1, 7))
    forecast.fit_polars(data, horizon=1, freq=1, lags=(7,)).predict()
    data = data.with_columns(heat=pl.col("y"), sky=pl.lit("sun"))
    with pytest.raises(ValueError, match="b has no heat .* no past columns"):
        forecast.fit_polars(data, horizon=1, freq=1, lags=(7,), past=("heat",))
    with pytest.raises(ValueError, match="b has no sky for the forecast"):
        forecast.fit_categorical_polars(
            data,
            horizon=1,
            freq=1,
            lags=(7,),
            past=("sky",),
            categorical=("sky",),
        )
