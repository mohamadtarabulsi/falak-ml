# SPDX-License-Identifier: SUL-1.0
"""Rules that every forecast must keep, checked on random panels."""

import dataclasses
import pathlib
import tempfile

import hypothesis
from hypothesis import strategies as st
import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast

# A fixed seed keeps CI repeatable. Raise max_examples to search further.
_FEW = hypothesis.settings(
    max_examples=12,
    deadline=None,
    derandomize=True,
    suppress_health_check=list(hypothesis.HealthCheck),
)
_MANY = hypothesis.settings(_FEW, max_examples=60)
_IDS = ("a", "B b", "é/7", "0", "007", "nan", "None", "a,b", "x y", "🛒")
_LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
# Two quick models keep automatic runs short.
_QUICK = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}


def _values(rng, kind, size):
    """Draws one series of a given character."""
    noise = rng.normal(size=size)
    if kind == "constant":
        return np.full(size, float(rng.integers(-3, 4)))
    if kind == "ties":
        return rng.integers(-1, 2, size=size).astype(float)
    if kind == "huge":
        return 1e9 * noise.cumsum()
    if kind == "tiny":
        return 1e-7 * noise
    if kind == "jump":
        return noise + 1e6 * (np.arange(size) >= rng.integers(size))
    return 10 * np.sin(np.arange(size) * 2 * np.pi / 7) + noise - 50


@st.composite
def _panels(draw, *, delay=False, periods=(32, 44)):
    """Builds shuffled daily rows for one to three unrelated series."""
    ids = draw(
        st.lists(st.sampled_from(_IDS), min_size=1, max_size=3, unique=True)
    )
    size = draw(st.integers(*periods))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    kinds = st.sampled_from(
        ("season", "constant", "ties", "huge", "tiny", "jump")
    )
    frame = pd.concat(
        pd.DataFrame(
            {
                "unique_id": key,
                "ds": pd.date_range("2024-01-20", periods=size),
                "y": _values(rng, draw(kinds), size),
            }
        )
        for key in ids
    )
    if delay:
        # Whole days release many labels exactly at a forecast origin.
        step = draw(st.sampled_from((1, 24)))
        most = 24 // step * draw(st.integers(1, 4))
        hours = step * rng.integers(0, most, size=len(frame))
        frame["available_at"] = frame["ds"] + pd.to_timedelta(hours, unit="h")
    return frame.sample(frac=1, random_state=rng).reset_index(drop=True)


def _priced(frame, lead, rng):
    """Adds a price for two more days, each announced some days ahead."""
    dates = frame["ds"].max() + pd.to_timedelta([1, 2], unit="D")
    ahead = pd.MultiIndex.from_product(
        [frame["unique_id"].unique(), dates], names=["unique_id", "ds"]
    )
    frame = pd.concat([frame, ahead.to_frame(index=False)], ignore_index=True)
    return frame.assign(
        price=rng.normal(size=len(frame)),
        known_at=frame["ds"] - pd.Timedelta(days=lead),
    )


def _models():
    return {"seasonal": forecast.seasonal(7), "ridge": forecast.regression()}


def _replace(frame, later, seed):
    """Swaps the targets of the given rows for unrelated numbers."""
    changed = frame.copy()
    rng = np.random.default_rng(seed)
    changed.loc[later, "y"] = 1e4 * rng.normal(size=int(later.sum())) - 7e4
    return changed


def _before(rows, cutoff, columns):
    """Returns the forecasts issued up to the cutoff in a fixed order."""
    keys = ["model", "unique_id", "origin", "ds"]
    rows = rows.loc[rows["origin"] <= cutoff, [*keys, *columns]]
    return rows.sort_values(keys, ignore_index=True)


def _run(frame, models, **options):
    return forecast.run(frame, models, **options).backtest


@_FEW
@hypothesis.given(
    data=st.data(),
    delay=st.booleans(),
    seed=st.integers(0, 99),
    call=st.sampled_from((forecast.backtest, _run)),
)
def test_backtest_ignores_everything_released_after_the_origin(
    data, delay, seed, call
):
    frame = data.draw(_panels(delay=delay, periods=(42, 50)))
    # A level of one half needs only one earlier error for a range.
    options = {"horizon": 2, "windows": 8, "level": 0.5}
    options |= {"ensemble": True, "select": True}
    first = call(frame, _models(), **options)
    assert first["lower"].notna().any()
    origins = sorted(first["origin"].unique())
    cutoff = data.draw(st.sampled_from(origins))
    released = frame["available_at"] if delay else frame["ds"]
    later = released >= cutoff
    hypothesis.assume(later.any())
    second = call(_replace(frame, later, seed), _models(), **options)
    columns = "reference prediction selected_model lower upper".split()
    pd.testing.assert_frame_equal(
        _before(first, cutoff, columns),
        _before(second, cutoff, columns),
        check_exact=True,
    )


@hypothesis.settings(_FEW, max_examples=8)
@hypothesis.given(
    data=st.data(), lead=st.integers(2, 5), seed=st.integers(0, 99)
)
def test_backtest_ignores_inputs_announced_after_the_origin(data, lead, seed):
    rng = np.random.default_rng(seed)
    frame = _priced(data.draw(_panels()), lead, rng)
    options = {"horizon": 2, "windows": 4, "known": ["price"], "level": None}
    first = forecast.backtest(frame, _models(), **options)
    cutoff = data.draw(st.sampled_from(sorted(first["origin"].unique())))
    later = frame["known_at"] >= cutoff
    observed = (frame["ds"] >= cutoff) & frame["y"].notna()
    changed = _replace(frame, observed, seed)
    changed.loc[later, "price"] = 1e3 * rng.normal(size=int(later.sum()))
    second = forecast.backtest(changed, _models(), **options)
    pd.testing.assert_frame_equal(
        _before(first, cutoff, ["prediction"]),
        _before(second, cutoff, ["prediction"]),
        check_exact=True,
    )
    frame.loc[frame["ds"] == cutoff, "known_at"] = cutoff
    with pytest.raises(ValueError, match="known_at"):
        forecast.backtest(frame, _models(), **options)


@_FEW
@hypothesis.given(frame=_panels(delay=True), seed=st.integers(0, 99))
def test_next_forecast_ignores_labels_that_are_still_pending(frame, seed):
    origin = frame["ds"].max() + pd.Timedelta(days=1)
    pending = frame["available_at"] >= origin
    first = forecast.predict(frame, _models(), horizon=2)
    second = forecast.predict(
        _replace(frame, pending, seed), _models(), horizon=2
    )
    pd.testing.assert_frame_equal(first, second, check_exact=True)


@hypothesis.settings(_FEW, max_examples=6)
@hypothesis.given(frame=_panels(), seed=st.integers(0, 99), step=st.data())
def test_validation_of_a_predictor_ignores_later_rows(frame, seed, step):
    def validate(rows):
        fitted = forecast.Predictor(2).fit(rows, _models(), windows=4)
        table = fitted.validation_predictions()
        # The blend is chosen on all windows, the candidates are not.
        return table[table["model"] != "ensemble"]

    first = validate(frame)
    cutoff = step.draw(st.sampled_from(sorted(first["origin"].unique())))
    second = validate(_replace(frame, frame["ds"] >= cutoff, seed))
    pd.testing.assert_frame_equal(
        _before(first, cutoff, ["prediction"]),
        _before(second, cutoff, ["prediction"]),
        check_exact=True,
    )


def _assert_nested(table, column, keys):
    """Checks that a higher quantile is never below a lower one."""
    wide = table.pivot(index=keys, columns=column, values="prediction")
    assert np.isfinite(wide.to_numpy()).all()
    assert (np.diff(wide.to_numpy(), axis=1) >= 0).all()


@hypothesis.settings(_FEW, max_examples=8)
@hypothesis.given(
    frame=_panels(periods=(42, 50)),
    by=st.sampled_from(("scaled", "horizon")),
)
def test_ranges_never_cross_and_wider_levels_contain_narrower(frame, by):
    by = by if by == "scaled" else (by,)
    fitted = forecast.Predictor(2).fit_single(
        frame, forecast.regression(), calibration_windows=9
    )
    for tail in (0.5, 0.2):
        bounds = [
            fitted.predict_intervals(level=level, by=by, lower_tail=tail)
            for level in (0.1, 0.3, 0.5)
        ]
        for table in bounds:
            assert (table["lower"] <= table["upper"]).all()
        for narrow, wide in zip(bounds, bounds[1:]):
            assert (wide["lower"] <= narrow["lower"]).all()
            assert (wide["upper"] >= narrow["upper"]).all()
    table = fitted.predict_quantiles(quantiles=(0.8, 0.2, 0.5), by=by)
    _assert_nested(table, "quantile", ["unique_id", "ds"])


@_FEW
@hypothesis.given(
    frame=_panels(), chosen=st.sampled_from(("last", "cycle", "trees"))
)
def test_quantile_models_never_cross(frame, chosen):
    model = {
        "last": forecast.baseline_quantiles(quantiles=_LEVELS),
        "cycle": forecast.baseline_quantiles(
            "seasonal_average", quantiles=_LEVELS
        ),
        "trees": forecast.forest_quantiles(quantiles=_LEVELS),
    }[chosen]
    future = forecast.future_frame(frame, 2, freq="D")
    history = frame.sort_values(["unique_id", "ds"], ignore_index=True)
    table = model(history, future, freq="D")
    _assert_nested(table, "quantile", ["unique_id", "ds"])


@st.composite
def _dirty(draw):
    """Adds the faults that clean_data repairs to a random panel."""
    frame = draw(_panels(periods=(20, 60)))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    size = len(frame)
    faults = draw(st.sets(st.sampled_from(("typo", "unit", "code", "empty"))))
    for fault in sorted(faults):
        rows = rng.choice(size, size=rng.integers(1, 4), replace=False)
        if fault in ("typo", "unit"):
            frame.loc[rows, "y"] *= 100 if fault == "typo" else 1000
        else:
            frame.loc[rows, "y"] = -999 if fault == "code" else np.nan
    if draw(st.booleans()):
        frame = frame.drop(index=rng.choice(size, size=2, replace=False))
    if draw(st.booleans()):
        frame = pd.concat([frame, frame.iloc[:3]])
    if draw(st.booleans()):
        frame["y"] = frame["y"].map(lambda y: "" if np.isnan(y) else str(y))
    return frame


@_MANY
@hypothesis.given(frame=_dirty())
def test_cleaning_keeps_the_original_and_settles_after_one_run(frame):
    untouched = frame.copy(deep=True)
    options = {"freq": "D", "as_of": "2025-01-01"}
    first = forecast.clean_data(frame, **options)
    pd.testing.assert_frame_equal(frame, untouched, check_exact=True)
    second = forecast.clean_data(first.data, **options)
    pd.testing.assert_frame_equal(first.data, second.data, check_exact=True)


@hypothesis.settings(_FEW, max_examples=6)
@hypothesis.given(frame=_panels(), missing=st.booleans(), plain=st.booleans())
def test_reopened_predictor_gives_the_same_forecast(frame, missing, plain):
    if missing:
        frame = frame[frame["ds"] != "2024-01-29"]
    fitted = forecast.Predictor(2, max_gap=int(missing)).fit(
        frame, _models(), windows=3, calibration_windows=8
    )
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "saved"
        fitted.save(path, data_only=plain)
        opened = forecast.Predictor.load(path, trusted=not plain)
    for name in ("predict", "predict_quantiles", "predict_intervals"):
        pd.testing.assert_frame_equal(
            getattr(fitted, name)(), getattr(opened, name)(), check_exact=True
        )


@hypothesis.settings(_FEW, max_examples=5)
@hypothesis.given(data=st.data(), delay=st.booleans(), seed=st.integers(0, 99))
def test_compared_quantiles_nest_reopen_and_ignore_later_rows(
    data, delay, seed
):
    frame = data.draw(_panels(delay=delay, periods=(40, 48)))
    levels = (0.2, 0.5, 0.8)
    trees = ensemble.RandomForestRegressor(n_estimators=8, random_state=0)
    trees = forecast.forest_quantiles(levels, estimator=trees)

    def fit(rows):
        return forecast.Predictor(2).fit_quantiles(
            rows,
            {"trees": trees},
            point_models={"ridge": forecast.regression()},
            windows=3,
            quantiles=levels,
        )

    fitted = fit(frame)
    issued = fitted.validation
    _assert_nested(issued, "quantile", ["model", "unique_id", "origin", "ds"])
    _assert_nested(fitted.future, "quantile", ["unique_id", "ds"])
    with tempfile.TemporaryDirectory() as folder:
        fitted.save(pathlib.Path(folder) / "saved")
        opened = forecast.AutoQuantiles.load(pathlib.Path(folder) / "saved")
    pd.testing.assert_frame_equal(
        fitted.predict_quantiles(), opened.predict_quantiles(), check_exact=True
    )
    cutoff = data.draw(st.sampled_from(sorted(issued["origin"].unique())))
    later = frame["available_at" if delay else "ds"] >= cutoff
    changed = fit(_replace(frame, later, seed)).validation
    columns = ["quantile", "prediction"]
    pd.testing.assert_frame_equal(
        _before(issued, cutoff, columns),
        _before(changed, cutoff, columns),
        check_exact=True,
    )


def _automatic(frame):
    return forecast.auto(
        frame, 2, quality="fast", pretrained=False, change=_QUICK
    )


@hypothesis.settings(_FEW, max_examples=3)
@hypothesis.given(frame=_panels(periods=(40, 60)))
def test_automatic_run_keeps_the_table_and_repeats_after_saving(frame):
    untouched = frame.copy(deep=True)
    result = _automatic(frame)
    pd.testing.assert_frame_equal(frame, untouched, check_exact=True)
    assert (result.forecast["low"] <= result.forecast["high"]).all()
    with tempfile.TemporaryDirectory() as folder:
        saved = result.save(pathlib.Path(folder) / "run")
        opened = forecast.Predictor.load(saved / "model.falak", trusted=True)
        again = forecast.advanced(frame, saved / "settings.json")
    pd.testing.assert_frame_equal(
        result.predictor.predict_intervals(),
        opened.predict_intervals(),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        result.forecast, again.forecast, check_exact=True
    )


@hypothesis.settings(_FEW, max_examples=3)
@hypothesis.given(
    frame=_panels(periods=(40, 60)), seed=st.integers(0, 99), step=st.data()
)
def test_tests_of_an_automatic_run_ignore_later_rows(frame, seed, step):
    # Repairs may look three rows ahead, so this run goes without them.
    settings = dataclasses.replace(_automatic(frame).settings, fix=[])

    def validate(rows):
        fitted = forecast.advanced(rows, settings).predictor
        table = fitted.validation_predictions()
        # The blend is chosen on all windows, the candidates are not.
        return table[table["model"] != "ensemble"]

    first = validate(frame)
    cutoff = step.draw(st.sampled_from(sorted(first["origin"].unique())))
    second = validate(_replace(frame, frame["ds"] >= cutoff, seed))
    pd.testing.assert_frame_equal(
        _before(first, cutoff, ["prediction"]),
        _before(second, cutoff, ["prediction"]),
        check_exact=True,
    )
