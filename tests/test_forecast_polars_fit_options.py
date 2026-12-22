# SPDX-License-Identifier: SUL-1.0
"""Exercise per-estimator fit options across the Polars workflows."""

import gc

import numpy as np
import pytest
from sklearn import base, pipeline

from falak_ml import forecast
from falak_ml.forecast import _candidate_errors as errors, _pooled

pl = pytest.importorskip("polars")


def _panel():
    return pl.DataFrame(
        {
            "unique_id": ["a"] * 20,
            "ds": range(20),
            "y": range(20),
            "weight": range(1, 21),
        }
    )


class _Level(base.RegressorMixin, base.BaseEstimator):
    """Fit a shifted mean and optionally simulate destructive centering."""

    def fit(
        self, features, y, *, increment=0, mutate=False, sample_weight=None
    ):
        self.value_ = np.average(y, weights=sample_weight) + increment
        if mutate:
            features.fill(0)
            y.fill(0)
            sample_weight.fill(0)
        return self

    def predict(self, features):
        return np.full(len(features), self.value_)


def test_fit_options_and_weights_are_isolated():
    """One estimator mutating its inputs leaves a second pipeline intact."""
    models = {
        "first": _Level(),
        "second": pipeline.Pipeline([("level", _Level())]),
    }
    options = {
        "first": {"increment": 2.25, "mutate": True},
        "second": {"level__increment": -3},
    }
    fit = forecast.fit_polars(
        _panel(),
        models,
        horizon=2,
        lags=[1],
        freq=1,
        sample_weight="weight",
        fit_kwargs=options,
    )
    rows = fit.predict()
    for lead in (1, 2):
        targets = np.arange(lead, 20)
        mean = np.average(targets, weights=targets + 1)
        for name, shift in (("first", 2.25), ("second", -3)):
            row = rows.filter(model=name, horizon=lead)
            assert row["prediction"].item() == pytest.approx(mean + shift)


@pytest.mark.parametrize("fitted", [False, True])
def test_inputs_are_copied_only_for_a_later_reader(monkeypatch, fitted):
    """The last estimator may write to the only copy of its inputs."""
    copies = []
    original = _pooled.Batch.fit

    def fit(batch, estimator, *, preserve, **options):
        copies.append(preserve)
        return original(batch, estimator, preserve=preserve, **options)

    monkeypatch.setattr(_pooled.Batch, "fit", fit)
    data = _panel().with_columns(pl.col("y", "weight").cast(pl.Float64))
    before = data.clone()
    model = forecast.fit_polars(
        data,
        {"first": _Level(), "last": _Level()},
        horizon=2,
        lags=[1],
        freq=1,
        sample_weight="weight",
        fit_kwargs={name: {"mutate": True} for name in ("first", "last")},
        fitted=fitted,
    )
    assert copies == [True, fitted] * 2
    assert data.equals(before)
    by_name = model.predict().partition_by("model", include_key=False)
    assert by_name[0].equals(by_name[1])


@pytest.mark.parametrize("fitted", [False, True])
def test_training_table_is_freed_before_the_estimator(monkeypatch, fitted):
    """Only in-sample estimates still need the table beside its arrays."""
    alive = []
    original = _pooled.Batch.fit

    def fit(batch, estimator, **options):
        # On the object itself, isinstance runs code of PyTorch's objects.
        kinds = ((x, type(x)) for x in gc.get_objects())
        tables = [x for x, kind in kinds if issubclass(kind, pl.DataFrame)]
        rows = [x for x in tables if {"y", "release", "lag1"} <= {*x.columns}]
        alive.append(bool(rows))
        return original(batch, estimator, **options)

    monkeypatch.setattr(_pooled.Batch, "fit", fit)
    models = {"level": _Level()}
    forecast.fit_polars(
        _panel(), models, horizon=2, lags=[1], freq=1, fitted=fitted
    )
    assert alive == [fitted] * 2


def test_fit_options_reach_each_refit():
    """A per-model fit option and a prediction callback both take effect."""
    kwargs = dict(
        models={"test": _Level()},
        fit_kwargs={"test": {"increment": 3}},
        horizon=2,
        windows=2,
        lags=[1],
        freq=1,
        after_predict=lambda rows: rows.with_columns(pl.col("prediction") + 1),
    )
    run = forecast.polars_run(_panel(), **kwargs)
    rows = forecast.polars_cv(_panel(), **kwargs)
    for frame in (rows, run.backtest, run.future):
        for row in frame.iter_rows(named=True):
            mean = (row["origin"] - 1 + row["horizon"]) / 2
            assert row["prediction"] == pytest.approx(mean + 4)


@pytest.mark.parametrize(
    "options",
    [
        [],
        {"other": {}},
        {"x": 2},
        {"x": {" ": 0}},
        {"x": {"step__sample_weight": 1}},
        {"x": {"eval_set": 1}},
        {"x": {"X": 1}},
        {"x": {"y": None}},
        {"x": {"increment": np.inf}},
        {"x": {"increment": [1, 2]}},
    ],
)
def test_fit_option_alignment_failures(options):
    """Reject malformed mappings and attempts to replace aligned inputs."""
    with pytest.raises(ValueError, match="fit_kwargs"):
        errors.capture(
            lambda models: forecast.fit_polars(
                _panel(), models, freq=1, horizon=1, fit_kwargs=options
            ),
            {"x": _Level()},
        )


def test_model_error_boundary():
    """Only failures inside fit should be attributed to a candidate."""

    def fit(models, weight=None):
        return forecast.fit_polars(
            _panel(),
            models,
            freq=1,
            horizon=1,
            sample_weight=weight,
            fit_kwargs={"x": {"unknown": 0}},
        )

    with pytest.raises(errors.EstimatorFailure, match="unknown"):
        errors.capture(fit, {"x": _Level()})
    with pytest.raises(ValueError, match="weight"):
        errors.capture(lambda models: fit(models, "no_weight"), {"x": _Level()})
