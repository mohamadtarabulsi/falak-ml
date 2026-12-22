# SPDX-License-Identifier: SUL-1.0
"""Checks coverage estimates, segment boundaries and delayed interpolation."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import seasonal
from falak_ml.forecast import segments


def _data(values, name="a", freq="D"):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2024-01-01", periods=len(values), freq=freq),
            "y": values,
        }
    )


def test_summary_csv(tmp_path):
    """Counts each type of absence, excluding future feature placeholders."""
    source = tmp_path / "sales.csv"
    source.write_text(
        "unique_id,ds,y\n"
        "NA,2024-01-03,1\n"
        "001,2024-01-01,0\n"
        "001,2024-01-03,\n"
        "001,2024-01-04,4\n"
        "001,2024-01-07,\n",
        encoding="utf-8",
    )
    report = segments.gap_summary(source, end="2024-01-05")
    assert report.unique_id.tolist() == ["001", "NA"]
    assert report.expected.tolist() == [5, 5]
    assert report.observed.tolist() == [2, 1]
    assert report.missing.tolist() == [3, 4]
    assert report.missing_ratio.tolist() == [0.6, 0.8]
    assert report.longest_gap.tolist() == [2, 2]
    assert report.late_start.tolist() == [0, 2]
    assert report.early_end.tolist() == [1, 2]
    assert report.absent.tolist() == [1, 0]
    assert report.blank.tolist() == [1, 0]
    assert report["first"].dt.day.tolist() == [1, 3]
    assert report["last"].dt.day.tolist() == [4, 3]
    assert segments.gap_summary(source).expected.tolist() == [4, 4]


def test_complete_grid_has_one_unchanged_panel():
    data = _data([1, 2, 3])
    report = segments.gap_summary(data)
    assert report.longest_gap.item() == report.missing.item() == 0
    (panel,) = segments.split_gaps(data)
    assert panel.filled.empty
    assert panel.frame.y.tolist() == [1, 2, 3]
    assert panel.next_date == pd.Timestamp("2024-01-04")


def test_interpolation_counts_periods_even_when_lengths_differ():
    data = _data([0, None, None, 9], freq="MS").drop(index=1)
    (panel,) = segments.split_gaps(data, freq="MS", min_gap_size=3)
    assert panel.frame.y.tolist() == [0, 9]
    history, _ = panel.window(panel.next_date, 1)
    np.testing.assert_allclose(history.y, [0, 3, 6, 9])
    audit = panel.filled
    assert audit.reason.tolist() == ["absent", "blank"]
    assert audit.left_ds.dt.month.tolist() == [1, 1]
    assert audit.right_ds.dt.month.tolist() == [4, 4]
    april_end = pd.Timestamp("2024-05-01") - pd.Timedelta(1, "ns")
    assert audit.available_at.tolist() == [april_end] * 2
    assert audit.right_available_at.tolist() == [april_end] * 2
    assert (audit.left_available_at < april_end).all()


def test_joint_breaks_differ_from_simultaneous_outages():
    data = pd.concat(
        [
            _data([1, None, 3, 4, None, None, 7, 8]),
            _data([10, 20, None, 40, None, None, 70, None], "b"),
        ]
    )
    pieces = list(segments.split_gaps(data, min_gap_size=2))
    assert [part.dates.day.tolist() for part in pieces] == [[1], [4], [7]]
    assert all(part.filled.empty for part in pieces)
    first, last = segments.split_gaps(data, min_gap_size=2, mode="all")
    assert first.dates.day.tolist() == [1, 2, 3, 4]
    assert first.filled.unique_id.tolist() == ["a", "b"]
    assert first.filled.filled_y.tolist() == [2, 30]
    assert last.dates.day.tolist() == [7]


def test_multiple_outages_around_partial_periods_skip_empty_spans():
    data = pd.concat(
        [
            _data([None, 2, None, 4, None, 6, None, 8]),
            _data([None, 2, None, None, None, 6, None, None], "b"),
        ]
    )
    pieces = segments.split_gaps(data, mode="all")
    assert [part.dates.day.tolist() for part in pieces] == [[2], [6]]


def test_interpolation_limit_is_per_series_in_all_mode():
    data = pd.concat([_data([1, None, None, 7]), _data([3, 2, 1, 0], "b")])
    with pytest.raises(ValueError, match="max_gap"):
        segments.split_gaps(data, mode="all")
    with pytest.raises(ValueError, match="max_gap"):
        segments.split_gaps(data, mode="all", max_gap=1)
    (panel,) = segments.split_gaps(data, mode="all", max_gap=2)
    np.testing.assert_allclose(panel.filled.filled_y, [3, 5])


@pytest.mark.parametrize("late", [1, 2, 3], ids=["left", "absence", "right"])
def test_strictly_waits_for_both_donors_and_detection(late):
    data = _data([1, 2, None, 4, 5, 6])
    origin = data.ds.iloc[5]
    data["available_at"] = data.ds
    data.loc[late, "available_at"] = origin
    (panel,) = segments.split_gaps(data, min_gap_size=2)
    assert panel.filled.available_at.item() == origin
    history, future = panel.window(origin, 1)
    assert history.y.tolist() == ([1] if late == 1 else [1, 2])
    assert future.ds.iloc[-1] == origin
    assert "y" not in future
    after, _ = panel.window(panel.next_date, 1, include_releases=True)
    assert after.y.tolist() == [1, 2, 3, 4, 5, 6]
    assert after.attrs["forecast_releases"][2] == origin


def test_delayed_donor_change_cannot_change_earlier_model_input():
    data = _data([1, 2, None, 4, 5, 6])
    data["available_at"] = data.ds
    data.loc[3, "available_at"] = data.ds.iloc[-1]
    (original,) = segments.split_gaps(data, min_gap_size=2)
    data.loc[3, "y"] = 1e6
    (changed,) = segments.split_gaps(data, min_gap_size=2)
    assert original.filled.filled_y.item() != changed.filled.filled_y.item()
    for origin in data.ds.iloc[2:]:
        for old, new in zip(
            original.window(origin, 1), changed.window(origin, 1), strict=True
        ):
            pd.testing.assert_frame_equal(old, new)


def test_only_observed_outcomes_update_metrics_and_calibration():
    (panel,) = segments.split_gaps(_data([1, 2, None, 4, 5, 6]), min_gap_size=2)
    run = panel.run(
        {"last": seasonal(1)},
        horizon=1,
        windows=4,
        ensemble=False,
        select=False,
    )
    assert run.backtest.ds.dt.day.tolist() == [4, 5, 6]
    assert run.backtest.actual.tolist() == [4, 5, 6]
    assert run.backtest.prediction.tolist() == [2, 4, 5]
    assert run.backtest.n_calibration.tolist() == [0, 1, 2]
    assert run.future.n_calibration.item() == 3
    assert run.leaderboard.n.item() == 3
    assert run.leaderboard.mae.item() == pytest.approx(4 / 3)


def test_known_features_visible_during_cut_and_future_suffix():
    data = pd.concat(
        [
            _data([1, 2, 3, 4, None]).assign(price=[1, 2, 3, 4, 5]),
            _data([10, 20, None, 40, None], "b").assign(price=[6, 7, 8, 9, 10]),
        ]
    ).assign(known_at="2023-12-01")
    before, after = segments.split_gaps(data, known=("price",))
    assert before.frame.y.tolist() == [1, 2, 10, 20]
    _, future = before.window(before.next_date, 1)
    assert list(future) == ["unique_id", "ds", "price"]
    assert future.price.tolist() == [3, 8]
    assert after.frame.y.tolist() == [4, 40]
    _, future = after.window(after.next_date, 1)
    assert future.price.tolist() == [5, 10]
    data.loc[data.ds.dt.day == 3, "known_at"] = "2024-01-03"
    before, _ = segments.split_gaps(data, known=("price",))
    with pytest.raises(ValueError, match="strictly before"):
        before.window(before.next_date, 1)


def test_missing_features_are_never_imputed():
    data = _data([1, None, 3]).assign(price=2.5, known_at="2023-12-01")
    (panel,) = segments.split_gaps(data, known=["price"], min_gap_size=2)
    history, _ = panel.window(panel.dates[2], 1)
    assert history.price.tolist() == [2.5]
    data = data.drop(index=1)
    with pytest.raises(ValueError, match="retained dates"):
        segments.split_gaps(data, known=["price"], min_gap_size=2)
    first, _ = segments.split_gaps(data, known=["price"])
    with pytest.raises(ValueError, match="Missing known"):
        first.window(first.next_date, 1)


def test_large_opposing_values_remain_finite():
    (panel,) = segments.split_gaps(_data([1e308, None, -1e308]), min_gap_size=2)
    assert panel.filled.filled_y.item() == 0


@pytest.mark.parametrize(
    "options, message",
    [
        ({"mode": "unknown"}, "mode"),
        ({"min_gap_size": True}, "min_gap_size"),
        ({"max_gap": 0}, "max_gap"),
        ({"known": "price"}, "known"),
        ({"max_cells": 1}, "max_cells"),
        ({"end": "2024-01-01"}, "end"),
    ],
)
def test_invalid_requests(options, message):
    with pytest.raises(ValueError, match=message):
        segments.split_gaps(_data([1, 2]), **options)


def test_no_joint_boundary():
    data = pd.concat([_data([1, None]), _data([None, 2], "b")])
    with pytest.raises(ValueError, match="every series"):
        segments.split_gaps(data)


@pytest.mark.parametrize("mode", ["any", "all"])
def test_random_panels_match_scalar_partition_and_interpolation(mode):
    """Checks hundreds of cells against a per-series NumPy calculation."""
    rng = np.random.default_rng(7825)
    values = rng.normal(size=(3, 160))
    values[rng.random(size=values.shape) < 0.28] = np.nan
    values[:, 67:72] = np.nan
    values[:, 78:80] = np.nan
    dates = pd.date_range("2024-01-01", periods=values.shape[1], freq="h")
    raw = pd.concat(
        [_data(row, str(i), freq="h") for i, row in enumerate(values)]
    ).sample(frac=1, random_state=123)
    panels = list(
        segments.split_gaps(
            raw, mode=mode, min_gap_size=2, max_gap=20, freq="h"
        )
    )

    missing = np.isnan(values)
    outage = any if mode == "any" else all
    blocks = []
    complete = []
    n_missing = 0
    for position, column in enumerate(missing.T):
        if outage(column):
            n_missing += 1
            if n_missing == 2 and complete:
                blocks.append(complete)
                complete = []
        else:
            n_missing = 0
            if not column.any():
                complete.append(position)
    if complete:
        blocks.append(complete)
    assert len(panels) == len(blocks)
    for panel, block in zip(panels, blocks, strict=True):
        steps = np.arange(block[0], block[-1] + 1)
        assert panel.dates.tolist() == dates[steps].tolist()
        training, _ = panel.window(panel.next_date, 1)
        assert len(panel.frame) == np.isfinite(values[:, steps]).sum()
        for i, row in enumerate(values):
            real = steps[np.isfinite(row[steps])]
            expected = np.interp(steps, real, row[real])
            actual = training.loc[training.unique_id == str(i), "y"]
            np.testing.assert_allclose(actual, expected, atol=1e-14)
