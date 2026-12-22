# SPDX-License-Identifier: SUL-1.0
"""Calendar inspection, causal fills and publication cutoffs."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import gaps
from falak_ml.forecast import runner
from falak_ml.forecast import seasonal


def _daily(values):
    dates = pd.date_range("2025-01-01", periods=len(values))
    return pd.DataFrame({"ds": dates, "y": values})


def _stores():
    first = _daily([0, 1, None, 3, 4, 5, None]).assign(unique_id="001")
    second = _daily([10, 11, 12, 13, 14, 15]).assign(unique_id="NA")
    return pd.concat([second.drop([0, 2, 5]), first])


def test_staggered_calendar_from_csv(tmp_path):
    """An extra future date is ignored, and ID strings survive expansion."""
    path = tmp_path / "daily.csv"
    _stores().to_csv(path, index=False)
    report = gaps.inspect_gaps(path)
    assert report["unique_id"].tolist() == ["001", "NA", "NA", "NA"]
    assert report["ds"].dt.day.tolist() == [3, 1, 3, 6]
    assert report["reason"].tolist() == [
        "blank",
        "late_start",
        "absent",
        "early_end",
    ]
    panel = gaps.prepare_gaps(path, max_gap=1)
    assert panel.dates.day.tolist() == [2, 3, 4, 5, 6]
    assert panel.next_date.day == 7
    assert panel.frame["y"].tolist() == [1, 3, 4, 5, 11, 13, 14]
    assert panel.filled["filled_y"].tolist() == [1, 11, 14]
    assert panel.filled["source_ds"].dt.day.tolist() == [2, 2, 5]
    train, future = panel.window(panel.next_date, 1)
    assert train["y"].tolist() == [1, 1, 3, 4, 5, 11, 11, 13, 14, 14]
    assert future["ds"].dt.day.tolist() == [7, 7]
    assert "y" not in future


def test_seasonal_donor_is_last_real_target_of_same_phase():
    panel = gaps.prepare_gaps(
        _daily([1, 2, 3, None, 5, 6, None, None, 999]),
        max_gap=2,
        period=3,
    )
    assert panel.filled["source_ds"].dt.day.tolist() == [1, 1, 5]
    assert panel.filled["filled_y"].tolist() == [1, 1, 5]
    assert panel.filled["reason"].tolist() == ["blank"] * 3
    expected = pd.Timestamp("2025-01-02") - pd.Timedelta(1, unit="ns")
    assert panel.filled["source_available_at"].iloc[0] == expected


def test_staggered_start_can_borrow_earlier_value_in_same_series():
    left = _daily([1, 2, None, 4]).assign(unique_id=1)
    right = _daily([5, 6, 7, 8]).iloc[2:].assign(unique_id=2)
    panel = gaps.prepare_gaps(pd.concat([left, right]), max_gap=1)
    assert panel.dates.day.tolist() == [3, 4]
    assert panel.filled["source_ds"].dt.day.tolist() == [2]
    assert panel.filled["filled_y"].tolist() == [2]


def test_trimmed_prefix_does_not_hide_gap_length():
    left = _daily([1, None, None, 4]).assign(unique_id="left")
    right = _daily([5, 6, 7, 8]).iloc[2:].assign(unique_id="right")
    with pytest.raises(ValueError, match="max_gap"):
        gaps.prepare_gaps(pd.concat([left, right]), max_gap=1)


def test_donor_and_detection_must_both_be_published():
    data = _daily([1, 2, None, None, 5])
    data["available_at"] = [
        "2025-01-01T07:00Z",
        "2025-01-05T01:00+01:00",
        "",
        "2025-01-07",
        "2025-01-05",
    ]
    panel = gaps.prepare_gaps(data, max_gap=2)
    assert panel.filled["source_available_at"].dt.day.tolist() == [5, 5]
    assert panel.filled["available_at"].dt.day.tolist() == [5, 7]
    assert panel.frame["available_at"].dt.hour.tolist() == [7, 0, 0]
    train, future = panel.window(pd.Timestamp("2025-01-05"), 1)
    assert train["y"].tolist() == [1]
    assert future["ds"].dt.day.tolist() == [2, 3, 4, 5]
    train, future = panel.window(panel.next_date, 1)
    assert train["y"].tolist() == [1, 2, 2]
    assert future["ds"].dt.day.tolist() == [4, 5, 6]


def test_missing_period_cannot_be_released_at_its_start():
    data = _daily([1, None, 3])
    panel = gaps.prepare_gaps(data.assign(available_at=data["ds"]), max_gap=1)
    expected = pd.Timestamp("2025-01-03") - pd.Timedelta(1, unit="ns")
    assert panel.filled["available_at"].iloc[0] == expected


def test_monthly_gaps_and_extended_end():
    data = pd.DataFrame({"ds": ["2024-01-01", "2024-03-01"], "y": [1, 3]})
    panel = gaps.prepare_gaps(data, freq="MS", end="2024-04-01", max_gap=1)
    assert panel.dates.month.tolist() == [1, 2, 3, 4]
    assert panel.next_date.month == 5
    assert panel.filled["reason"].tolist() == ["absent", "early_end"]
    assert panel.filled["available_at"].dt.day.tolist() == [29, 30]
    assert panel.filled["filled_y"].tolist() == [1, 3]


def test_known_features_require_dense_rows_and_prior_publication():
    data = _daily([1, None, 3, None]).assign(
        promotion=[0, 1, 0, 1], known_at="2024-12-01"
    )
    options = {"max_gap": 1, "known": ["promotion"]}
    panel = gaps.prepare_gaps(data, **options)
    train, future = panel.window(panel.next_date, 1)
    assert train["promotion"].tolist() == [0, 1, 0]
    assert future["promotion"].tolist() == [1]
    assert set(future) == {"ds", "unique_id", "promotion"}
    with pytest.raises(ValueError, match="Provide known"):
        gaps.prepare_gaps(data.drop(index=1), **options)
    with pytest.raises(ValueError, match="through forecast horizon"):
        panel.window(panel.next_date, 2)
    data.loc[1, "known_at"] = "2025-01-04"
    late = gaps.prepare_gaps(data, **options)
    with pytest.raises(ValueError, match="strictly before"):
        late.window(late.next_date, 1)


def test_random_panels_have_only_earlier_same_phase_donors():
    rng = np.random.default_rng(46)
    dates = pd.date_range("2023-01-01", periods=80, freq="h")
    for period in (1, 2, 7, 24):
        entries = []
        expected = []
        for key in ("alpha", "beta", "gamma"):
            latest = {}
            for step, date in enumerate(dates):
                value = float(rng.normal())
                if step < period or step == 79 or rng.random() < 0.55:
                    latest[step % period] = (date, value)
                    entries.append((key, date, value))
                else:
                    expected.append((key, date, *latest[step % period]))
                    if rng.random() < 0.4:
                        entries.append((key, date, None))
        data = pd.DataFrame(entries[::-1], columns=["unique_id", "ds", "y"])
        panel = gaps.prepare_gaps(data, period=period, freq="h", max_gap=80)
        cols = ["unique_id", "ds", "source_ds", "filled_y"]
        assert list(panel.filled[cols].itertuples(index=False)) == expected


@pytest.mark.parametrize(
    "options, message",
    [
        ({"max_gap": False}, "max_gap"),
        ({"period": 0}, "period"),
        ({"period": 20}, "No earlier"),
        ({"end": "2024-01-01"}, "precede"),
        ({"end": "2025-01-04T06:00"}, "align"),
        ({"end": "January"}, "end"),
        ({"known": "bad"}, "sequence"),
        ({"freq": "ns"}, "max_cells"),
        ({"max_cells": 0}, "max_cells"),
    ],
)
def test_invalid_grid_options(options, message):
    args = {"max_gap": 1, **options}
    with pytest.raises(ValueError, match=message):
        gaps.prepare_gaps(_daily([1, None, 3]), **args)


def test_calendar_limit_includes_future_rows_and_ids():
    with pytest.raises(ValueError, match="max_cells"):
        gaps.inspect_gaps(_stores(), max_cells=13)
    data = pd.DataFrame({"ds": ["2025-01-01", "2025-07-01"], "y": [1, 2]})
    with pytest.raises(ValueError, match="max_cells"):
        gaps.inspect_gaps(data, freq="MS", max_cells=6)


def test_disallow_duplicate_keys_and_empty_series():
    data = _daily([1, None])
    with pytest.raises(ValueError, match="Duplicate"):
        gaps.inspect_gaps(pd.concat([data, data]))
    with pytest.raises(ValueError, match="at least one"):
        gaps.inspect_gaps(data.iloc[1:])


@pytest.mark.parametrize("release", ["", None, "2024-12-31", "invalid"])
def test_observed_targets_require_valid_release_if_column_exists(release):
    data = _daily([1, None, 3])
    data["available_at"] = [release, None, "2025-01-03"]
    with pytest.raises(ValueError, match="available_at"):
        gaps.prepare_gaps(data, max_gap=1)


def _constant(value):
    def forecast(history, future, *, freq):
        assert not history.empty
        assert freq == "D"
        return future.assign(prediction=value)

    return forecast


def test_fills_do_not_update_selector_scores_or_calibration():
    # Scoring the filled zero would break the tie in favor of the wrong model.
    panel = gaps.prepare_gaps(_daily([0, None, 10]), max_gap=1)
    panel.filled.drop(index=0, inplace=True)
    result = panel.run(
        {"zero": _constant(0), "ten": _constant(10)},
        horizon=1,
        windows=2,
        ensemble=False,
        level=0.5,
    )
    assert result.backtest["actual"].tolist() == [10] * 3
    assert result.backtest["n_calibration"].tolist() == [0] * 3
    assert result.leaderboard["n"].tolist() == [1] * 3
    assert result.leaderboard["model"].iloc[0] == "ten"
    auto = result.future.loc[result.future["model"] == "auto"].iloc[0]
    assert auto["selected_model"] == "ten"
    assert auto["n_calibration"] == 1
    assert auto["lower"] == 0 and auto["upper"] == 20


def test_overlapping_windows_filter_exact_pairs_and_leads():
    panel = gaps.prepare_gaps(_stores(), max_gap=1)
    models = {"last": seasonal(1)}
    scores = panel.backtest(models, horizon=2, step=1, windows=3, level=None)
    assert len(scores) == 9
    assert scores["ds"].dt.day.min() == 4
    assert len(scores[scores["ds"].dt.day == 6]) == 1
    assert "lower" not in scores
    result = panel.run(models, horizon=2, step=1, windows=3)
    counts = result.future.query("model == 'last'")["n_calibration"]
    assert counts.tolist() == [2, 3, 2, 2]


def test_no_published_labels_for_last_window_still_allows_predict():
    panel = gaps.prepare_gaps(_daily([1, 2]), end="2025-01-03", max_gap=1)
    models = {"last": seasonal(1)}
    with pytest.raises(ValueError, match="No observed"):
        panel.backtest(models, horizon=1, windows=1)
    future = panel.predict(models, horizon=2)
    assert future["ds"].dt.day.tolist() == [4, 5]
    assert future["prediction"].tolist() == [2, 2]
    with pytest.raises(ValueError, match="requires a level"):
        panel.backtest(
            models, horizon=1, windows=1, calibration_window=3, level=None
        )


@pytest.mark.parametrize(
    "options",
    [{"direction": True}, {"metric": "smape", "direction_penalty": 0.5}],
)
def test_dense_inputs_match_standard_runner(options):
    data = _daily([1, 2, 3, 1, 2, 5, 4, 6, 0])
    clean = gaps.prepare_gaps(data, max_gap=1)
    assert clean.filled.empty
    models = {"last": seasonal(1), "lag2": seasonal(2)}
    settings = dict(horizon=2, windows=3, level=0.5, **options)
    expected = runner.run(data, models, **settings)
    result = clean.run(models, **settings)
    pd.testing.assert_frame_equal(result.backtest, expected.backtest)
    pd.testing.assert_frame_equal(result.future, expected.future)
    pd.testing.assert_frame_equal(result.leaderboard, expected.leaderboard)


def test_late_actual_and_fills_both_excluded_from_calibration():
    data = _daily([5, 6, None, 8, 9])
    data["available_at"] = [
        "2025-01-01",
        "2025-01-05",
        "",
        "2025-01-04",
        "2025-01-05",
    ]
    panel = gaps.prepare_gaps(data, max_gap=1)
    models = {"last": seasonal(1)}
    scores = panel.backtest(models, horizon=1, windows=4)
    assert scores["actual"].tolist() == [6, 8, 9]
    assert scores["prediction"].tolist() == [5, 5, 5]
    assert scores["n_calibration"].tolist() == [0, 0, 1]
    assert scores["bridge"].tolist() == [0, 2, 3]


def test_later_values_cannot_change_predictions_at_earlier_origins():
    models = {"last": seasonal(1)}
    histories = []
    for target in (3, 900):
        frame = _daily([1, None, target, 4])
        panel = gaps.prepare_gaps(frame, max_gap=1)
        result = panel.backtest(models, horizon=1, windows=2)
        histories.append(result.iloc[0]["prediction"])
    assert histories == [1, 1]
