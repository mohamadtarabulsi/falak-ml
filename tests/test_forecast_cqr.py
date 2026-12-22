# SPDX-License-Identifier: SUL-1.0
"""Check calibration ranks, release cutoffs and out-of-sample coverage."""

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy

from falak_ml import forecast
from falak_ml.forecast.cqr import conformalized_quantiles


def _frame(truth, *, start=0, levels=(0.1, 0.9), bounds=(-1.0, 1.0), lead=1):
    dates = pd.date_range("2000-01-01", periods=len(truth)) + np.timedelta64(
        start, "D"
    )
    base = pd.DataFrame(
        {
            "model": "q",
            "unique_id": "a",
            "ds": dates,
            "origin": dates - np.timedelta64(lead - 1, "D"),
            "horizon": lead,
            "available_at": dates,
            "actual": truth,
        }
    )
    return pd.concat(
        [
            base.assign(quantile=q, prediction=p)
            for q, p in zip(levels, bounds, strict=True)
        ]
    )


def _live(count=1, *, start=30, **options):
    return _frame(np.zeros(count), start=start, **options).drop(
        columns=["actual", "available_at"]
    )


def test_exact_rank_and_asymmetric_endpoints():
    """The decimal rank 25 * 0.56 is 14, even if float arithmetic rounds up."""
    options = dict(levels=(0.11, 0.5, 0.67), bounds=(0.0, 3.0, 4.0))
    calibration = _frame(np.arange(5, 29), **options)
    targets = _live(**options)
    original = calibration.copy()
    result = conformalized_quantiles(
        calibration, targets, level=0.56, lower_tail=0.25
    )
    pd.testing.assert_frame_equal(calibration, original)
    assert "actual" not in result
    assert "available_at" not in result
    row = result.iloc[0]
    assert row.n_calibration == 24
    assert (row.raw_lower, row.prediction, row.raw_upper) == (0, 3, 4)
    assert (row.lower, row.correction, row.upper) == (-14, 14, 18)


def test_strict_releases_and_no_reuse_of_target_labels():
    """A late value changes calibration only after its publication."""
    past = _frame([100, -2, 3, -4, 5])
    targets = _frame([999, 0], start=5)
    past.loc[past.actual == 100, "available_at"] = targets.origin.min()
    result = conformalized_quantiles(past, targets)
    np.testing.assert_array_equal(result.n_calibration, [4, 5])
    np.testing.assert_array_equal(result.correction, [4, 99])
    np.testing.assert_array_equal(result.prediction, [0, 0])
    alternate = conformalized_quantiles(past, targets.assign(actual=0))
    pd.testing.assert_frame_equal(alternate, result.assign(actual=0))
    limited = conformalized_quantiles(past, targets, window=4)
    np.testing.assert_array_equal(limited.n_calibration, [4, 4])
    np.testing.assert_array_equal(limited.correction, [4, 99])


def test_no_interpolation_for_small_or_missing_groups():
    data = _frame([1.0, 2, 3, 4])
    targets = pd.concat([_live(), _live().assign(unique_id="unseen")])
    result = conformalized_quantiles(data, targets, window=3)
    np.testing.assert_array_equal(result.n_calibration, [3, 0])
    assert result[["lower", "correction", "upper"]].isna().all().all()
    pooled = conformalized_quantiles(data, targets, by=("horizon",))
    np.testing.assert_array_equal(pooled.upper, [4, 4])


def test_models_and_horizons_stay_separate_under_series_pooling():
    history, live = [], []
    for lead in (1, 2):
        for model, multiplier in (("q", 1), ("r", 3)):
            for series, n in (("a", 2), ("b", 3)):
                bounds = (0, lead * multiplier)
                past = _frame([9] * n, bounds=bounds, lead=lead)
                history.append(past.assign(model=model, unique_id=series))
                live.append(
                    _live(lead=lead).assign(model=model, unique_id=series)
                )
    calibration = pd.concat(history).sample(frac=1, random_state=42)
    future = pd.concat(live)
    result = conformalized_quantiles(calibration, future, by=["horizon"])
    for row in result.itertuples():
        assert row.n_calibration == 5
        assert row.correction == 9 - row.horizon * (
            1 if row.model == "q" else 3
        )
    global_fit = conformalized_quantiles(calibration, future, by=())
    assert (global_fit.n_calibration == 10).all()


def test_excessive_shrinkage_collapses_to_midpoint_without_reversing_limits():
    past = _frame([0] * 9, bounds=(-5, 5))
    wide = _live(start=12, bounds=(-10, 15))
    narrow = _live(start=13, bounds=(10, 11))
    result = conformalized_quantiles(past, pd.concat([narrow, wide]))
    np.testing.assert_array_equal(result.correction, [-5, -5])
    np.testing.assert_array_equal(result.collapsed, [False, True])
    np.testing.assert_array_equal(result.lower, [-5, 10.5])
    np.testing.assert_array_equal(result.upper, [10, 10.5])


def test_holdout_coverage_of_an_underdispersed_model():
    """Independent 80% bands should cover about 80% after calibration."""
    rng = np.random.default_rng(2026)
    past = _frame(rng.standard_normal(4000), bounds=(-0.1, 0.3))
    held_out = _frame(rng.standard_normal(5000), start=4000, bounds=(-0.1, 0.3))
    observed = conformalized_quantiles(past, held_out)
    raw = observed.assign(lower=observed.raw_lower, upper=observed.raw_upper)
    corrected = forecast.interval_diagnostics(
        observed, by=("horizon",), level=0.8
    ).iloc[0]
    assert forecast.interval_diagnostics(raw, level=0.8).iloc[0].coverage < 0.2
    assert corrected.n_intervals == 5000
    assert 0.77 < corrected.coverage < 0.83
    assert (
        corrected.n_below + corrected.n_above
        == (~observed.actual.between(observed.lower, observed.upper)).sum()
    )


def test_from_quantile_regression_to_future_and_diagnostics():
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=80),
            "y": np.arange(80) % 7,
        }
    )
    model = forecast.quantile_regression(
        (0.15, 0.5, 0.95),
        estimator_factory=lambda q: dummy.DummyRegressor(
            strategy="quantile", quantile=q
        ),
    )
    models = {"weekly": model}
    rows = forecast.probabilistic(data, models, horizon=2, windows=6)
    future = forecast.probabilistic(data, models, horizon=2)
    forecasted = conformalized_quantiles(rows, future, lower_tail=0.75)
    assert forecasted["n_calibration"].tolist() == [6, 6]
    test_origin = rows.origin.max()
    bands = conformalized_quantiles(
        rows[rows.ds < test_origin],
        rows[rows.origin == test_origin],
        lower_tail=0.75,
    )
    report = forecast.interval_diagnostics(bands, level=0.8, lower_tail=0.75)
    assert report.iloc[0].n_intervals == 2


@pytest.mark.parametrize(
    "options",
    [
        {"window": 0},
        {"by": "horizon"},
        {"by": ("model",)},
        {"by": ("horizon", "horizon")},
        {"lower_tail": 0},
        {"level": True},
        {"level": 1e-14},
        {"level": 0.9},
    ],
)
def test_invalid_settings_or_missing_quantile(options):
    with pytest.raises(ValueError):
        conformalized_quantiles(_frame([0] * 5), _live(), **options)


@pytest.mark.parametrize("bad_target", [False, True])
def test_rejects_crossing_even_in_intermediate_quantiles(bad_target):
    past, target = _frame([0] * 5), _live()
    options = dict(levels=(0.1, 0.5, 0.9), bounds=(0, 5, 4))
    if bad_target:
        target = _live(**options)
    else:
        past = _frame([0] * 5, **options)
    with pytest.raises(ValueError, match="nondecreasing"):
        conformalized_quantiles(past, target)


def test_invalid_grids_dates_and_actuals():
    past, live = _frame([1] * 5), _live()
    malformed = [
        past.assign(actual=np.inf),
        past.assign(prediction=np.nan),
        past.assign(train_end=past.origin),
        past.assign(available_at=past.ds - np.timedelta64(1, "D")),
        past.rename(columns={"quantile": "sample"}).assign(
            sample=(past["quantile"] > 0.5).astype(int)
        ),
        pd.concat([past, past]),
        pd.concat([past, past.assign(model="other", actual=5)]),
        pd.concat(
            [past, past.assign(origin=past.origin - np.timedelta64(1, "D"))]
        ),
        past.iloc[:-1],
        live,
    ]
    for frame in malformed:
        with pytest.raises(ValueError):
            conformalized_quantiles(frame, live)
    with pytest.raises(ValueError, match="model"):
        conformalized_quantiles(past, live.assign(model="unknown"))
    with pytest.raises(ValueError, match="precede"):
        conformalized_quantiles(past, _live(start=4))
    with pytest.raises(ValueError, match="precede"):
        conformalized_quantiles(past, _live(start=5, lead=2))


def test_overflow_is_explicit():
    extreme = np.finfo(float).max
    past = _frame([extreme] * 4, bounds=(-extreme, -extreme))
    with pytest.raises(ValueError, match="float64"):
        conformalized_quantiles(past, _live())
    with pytest.raises(ValueError, match="float64"):
        conformalized_quantiles(
            _frame([extreme] * 4), _live(bounds=(0, extreme))
        )


def test_ambiguous_median_and_missing_endpoints():
    past = _frame([0] * 5)
    target = _live(levels=(0.1, 0.5, 0.5 + 1e-14, 0.9), bounds=(1, 2, 2, 3))
    with pytest.raises(ValueError, match="median"):
        conformalized_quantiles(past, target)
    with pytest.raises(ValueError, match=r"unique endpoints at .*0.1, 0.9"):
        conformalized_quantiles(past, _live(levels=(0.1, 0.8)))


def test_one_target_date_per_issue_even_when_leads_differ():
    past = _frame([1] * 5)
    duplicate = pd.concat([past, past.assign(horizon=2)])
    with pytest.raises(ValueError, match="Repeated target date"):
        conformalized_quantiles(duplicate, _live())


def test_independent_tails_keep_center_and_wait_for_publication():
    """Each tail uses its own signed rank on strictly earlier releases."""
    history = _frame([-3.0, *([0.0] * 7), 6.0, 20.0])
    history.loc[history.actual == 20, "available_at"] = pd.Timestamp(
        "2000-01-31"
    )
    result = conformalized_quantiles(history, _live(2), symmetric=False)
    np.testing.assert_array_equal(result.n_calibration, [9, 10])
    np.testing.assert_array_equal(result.lower_correction, [2, 2])
    np.testing.assert_array_equal(result.upper_correction, [5, 19])
    np.testing.assert_array_equal(result.lower, [-3, -3])
    np.testing.assert_array_equal(result.upper, [6, 20])
    np.testing.assert_array_equal(result.prediction, [0, 0])
    assert "correction" not in result


def test_one_tail_can_have_too_few_observations():
    """The 95th percentile needs 19 releases, the 85th only six."""
    options = dict(levels=(0.15, 0.95))
    result = conformalized_quantiles(
        _frame([-4.0] * 6, **options),
        _live(**options),
        symmetric=False,
        lower_tail=0.75,
    )
    assert result.lower.item() == -4
    assert np.isnan(result.upper.item())
    assert np.isnan(result.upper_correction.item())


def test_separate_tails_widen_to_forecast_median_when_needed():
    """A one-sided calibration bias must not invert the median and a limit."""
    history = _frame([10.0] * 9)
    forecast_rows = _live(levels=(0.1, 0.5, 0.9), bounds=(0, 1, 1))
    result = conformalized_quantiles(history, forecast_rows, symmetric=False)
    assert result.collapsed.item()
    assert result.lower_correction.item() == -11
    assert result.lower.item() == result.prediction.item() == 1
    assert result.upper.item() == 10


@pytest.mark.parametrize("symmetric", [False, True])
def test_width_scaling_across_series_and_zero_width(symmetric):
    """Scale each observation before ranking and undo in target units."""
    narrow = _frame([2.0] * 9)
    wide = _frame([15.0] * 9, bounds=(-10, 10)).assign(unique_id="b")
    point = _frame([1.0] * 9, bounds=(0, 0)).assign(unique_id="c")
    history = pd.concat([narrow, wide, point])
    future = pd.concat(
        [
            _live(bounds=(-5, 5)),
            _live(bounds=(0, 0)).assign(unique_id="d"),
        ]
    )
    result = conformalized_quantiles(
        history, future, by=(), width_floor=2.0, symmetric=symmetric
    ).sort_values("unique_id")
    np.testing.assert_array_equal(result.upper, [10, 1])
    np.testing.assert_array_equal(
        result.lower, [0, 0] if not symmetric else [-10, -1]
    )
    np.testing.assert_array_equal(result.n_calibration, [27, 27])


@pytest.mark.parametrize("floor", [True, 0, -1, np.inf, np.nan, "2"])
def test_invalid_width_floor(floor):
    with pytest.raises(ValueError, match="width_floor"):
        conformalized_quantiles(_frame([1.0]), _live(), width_floor=floor)


def test_invalid_calibration_mode():
    with pytest.raises(ValueError, match="symmetric"):
        conformalized_quantiles(_frame([1.0]), _live(), symmetric="yes")
