# SPDX-License-Identifier: SUL-1.0
"""Test rolling Polars forecasts with skipped leads and prediction callbacks."""

import numpy as np
import pytest
from sklearn import base

from falak_ml.forecast import fit_polars, polars_cv, polars_run

pl = pytest.importorskip("polars")


class _Echo(base.BaseEstimator):
    """Expose the effect of feedback on the first lag."""

    def fit(self, features, target):
        """Accept a feature matrix and one target per row."""
        assert len(features) == len(target)
        return self

    def predict(self, features):
        """Return the first feature unchanged."""
        return features[:, 0]


def _history(size=30, start=0, uid="a"):
    """Construct a linear history with a known promo calendar."""
    return pl.DataFrame(
        {
            "unique_id": [uid] * size,
            "ds": range(size),
            "y": np.arange(size, dtype=float) + start,
            "promo": np.arange(size) % 3,
            "known_at": [-1] * size,
        }
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_no_future_plan(strategy, monkeypatch):
    """Match historical rows without requiring a plan for the final fit."""

    def fail(*_args, **_kwargs):
        raise AssertionError("Unexpected pandas conversion")

    monkeypatch.setattr(pl.DataFrame, "to_pandas", fail)
    options = dict(
        horizon=[1, 3],
        windows=5,
        step=1,
        refit=2,
        level=0.5,
        calibration_window=2,
        known=("promo",),
        freq=1,
        strategy=strategy,
    )
    data = _history(33).with_columns(
        y=pl.when(pl.col("ds") < 30).then(pl.col("y"))
    )
    expected = polars_run(data, **options).backtest
    actual = polars_cv(_history().lazy(), **options)
    assert actual.equals(expected)
    assert actual["n_calibration"].max() == 2
    changed = data.with_columns(
        promo=pl.when(pl.col("ds") >= 30).then(400).otherwise(pl.col("promo"))
    )
    assert polars_cv(changed, **options).equals(actual)


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_embargo_against_manual_origins(strategy):
    """Compare with independent fits on exactly the available history."""
    options = dict(strategy=strategy, freq=1, max_history=16, lags=(1,))
    history = _history().with_columns(y=pl.col("y") % 7)
    rows = polars_cv(history, horizon=[1, 3], windows=3, gap=2, **options)
    assert rows["origin"].to_list() == [19, 19, 22, 22, 25, 25]
    assert rows["horizon"].to_list() == [3, 5] * 3
    assert (rows["ds"] == rows["origin"] + rows["horizon"] - 1).all()
    for origin in [19, 22, 25]:
        prefix = history.head(origin)
        expected = fit_polars(prefix, horizon=[3, 5], **options).predict()
        subset = rows.filter(pl.col("origin") == origin)
        assert subset.select(expected.columns).equals(expected)


def test_embargo_no_leakage():
    """Ignore embargo targets and hide labels released at the cutoff."""
    options = dict(
        windows=1, horizon=2, gap=2, freq=1, strategy="recursive", lags=(1,)
    )
    history = _history().with_columns(
        available_at=pl.when(pl.col("ds") == 29)
        .then(30)
        .otherwise(pl.col("ds"))
    )
    altered = history.with_columns(
        y=pl.when(pl.col("ds").is_in([26, 27, 29]))
        .then(1e6)
        .otherwise(pl.col("y"))
    )
    expected = polars_cv(history, **options)
    assert expected["y"].to_list() == [28.0, None]
    assert polars_cv(altered, **options).equals(expected)


@pytest.mark.parametrize(
    "options", [{"strategy": "recursive"}, {"differences": 1}]
)
def test_bridge_check_before_callbacks(options):
    """Prevent a callback from observing covariates published too late."""
    data = _history().with_columns(
        known_at=pl.when(pl.col("ds") == 27).then(26).otherwise(-1)
    )

    def fail(frame):
        del frame
        raise AssertionError("An unreleased plan reached the callback")

    kwargs = dict(horizon=2, gap=2, windows=1, freq=1, known=("promo",))
    with pytest.raises(ValueError, match="known_at"):
        polars_cv(data, **kwargs, **options, before_predict=fail)
    # Direct level models can skip the two bridge covariates entirely.
    assert polars_cv(data, **kwargs).height == 2


def test_keyed_feedback():
    """Keep callbacks scoped to one model and lead, including the bridge."""
    calls = []
    keys = ["unique_id", "ds", "origin", "horizon", "model"]

    def before(rows):
        assert rows.columns == keys + ["lag1"]
        assert rows["unique_id"].to_list() == ["a", "b"]
        calls.append((rows["model"][0], rows["horizon"][0]))
        return rows.with_columns(pl.col("lag1") + 1)

    def after(rows):
        assert rows.columns == keys + ["prediction"]
        bonus = 2 if rows["model"][0] == "first" else 0
        return rows.with_columns(pl.col("prediction") + bonus)

    data = pl.concat([_history(start=10, uid="b"), _history()])
    result = polars_cv(
        data,
        {"first": _Echo(), "second": _Echo()},
        freq=1,
        strategy="recursive",
        lags=(1,),
        windows=1,
        gap=1,
        horizon=2,
        before_predict=before,
        after_predict=after,
    )
    assert calls == [(m, h) for m in ("first", "second") for h in (1, 2, 3)]
    assert result["prediction"].to_list() == [32, 35, 42, 45, 28, 29, 38, 39]


def test_original_units_and_state_isolation():
    """Reapply the log, differences and scaling to edited recursive lags."""
    fitted = fit_polars(
        _history(),
        {"echo": _Echo()},
        lags=(1,),
        freq=1,
        strategy="recursive",
        differences=1,
        scale=True,
        log1p=True,
        horizon=[2],
    )
    baseline = fitted.predict()
    seen = []

    def after(rows):
        seen.append(rows["prediction"][0])
        if rows["horizon"][0] == 1:
            return rows.with_columns(prediction=pl.lit(59.0))
        return rows

    modified = fitted.predict(after_predict=after)
    # Forecast in log space by repeating the preceding log difference.
    assert seen == pytest.approx([30**2 / 29 - 1, 60**2 / 30 - 1])
    assert modified["prediction"][0] == pytest.approx(seen[-1])
    assert fitted.predict().equals(baseline)
    with pytest.raises(ValueError, match="log1p"):
        fitted.predict(after_predict=lambda f: f.with_columns(prediction=-2))


def test_unchanged_hooks():
    """Do not perturb transformed predictions or mutate fitted state."""
    rows = pl.concat([_history(start=100, uid="b"), _history()])
    options = dict(
        freq=1,
        differences=(1, 3),
        scale="robust",
        log1p=True,
        strategy="recursive",
        horizon=[1, 4],
        windows=2,
        refit=False,
    )
    result = polars_run(rows, **options)
    hooked = polars_run(
        rows, **options, before_predict=lambda f: f, after_predict=lambda f: f
    )
    assert hooked.backtest.equals(result.backtest)
    assert hooked.future.equals(result.future)


def test_run_callback_scope():
    """Run hooks on both historical and final paths without saving them."""
    run = polars_run(
        _history(),
        freq=1,
        horizon=2,
        windows=1,
        strategy="stacked",
        after_predict=lambda f: f.with_columns(prediction=-17),
        before_predict=lambda f: f,
    )
    assert run.backtest["prediction"].to_list() == [-17, -17]
    assert run.future["prediction"].to_list() == [-17, -17]
    assert (run.fitted.predict()["prediction"] > 0).all()


def test_hook_contract():
    """Reject invalid keys, schema changes, missing and nonnumeric values."""
    data = pl.concat([_history(), _history(uid="b")])
    fitted = fit_polars(data, horizon=1, freq=1, lags=(1,))
    with pytest.raises(TypeError, match="after_predict"):
        fitted.predict(after_predict=1)
    for hook in [
        lambda f: None,
        lambda f: f.reverse(),
        lambda f: f.drop("model"),
        lambda f: f.with_columns(origin=0),
        lambda f: f.with_columns(horizon=pl.col("horizon").cast(pl.Float64)),
        lambda f: f.with_columns(lag1=float("inf")),
        lambda f: f.with_columns(lag1=pl.lit("10")),
    ]:
        with pytest.raises(ValueError, match="before_predict"):
            fitted.predict(before_predict=hook)
    for value in [True, None, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="after_predict"):
            fitted.predict(
                after_predict=lambda f, v=value: f.with_columns(prediction=v)
            )


@pytest.mark.parametrize("gap", [-1, False, 1.5, None, np.timedelta64(0, "ns")])
def test_bad_gap(gap):
    """Reject invalid embargo lengths."""
    with pytest.raises(ValueError, match="gap"):
        polars_cv(_history(), freq=1, horizon=1, windows=1, gap=gap)


def test_end_of_calendar():
    """Only the label cutoff must fit beyond the last historical date."""
    history = _history().with_columns(ds=pl.col("ds") + (2**63 - 31))
    rows = polars_cv(history, freq=1, windows=1, horizon=3, gap=np.int64(1))
    assert rows["ds"][-1] == 2**63 - 2
