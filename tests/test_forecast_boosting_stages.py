# SPDX-License-Identifier: SUL-1.0
"""Verify staged evaluation, loss weighting and synchronized early stopping."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import fit_boosted_cv, fit_polars_boosted_cv

pytest.importorskip("lightgbm")


def _fit(backend, **kwargs):
    """Train with identical inputs on each frame backend."""
    steps = np.arange(74)
    data = pd.DataFrame(
        {
            "unique_id": "A",
            "ds": pd.date_range("2020", periods=len(steps)),
            "y": steps % 7 + 1.3 * np.sin(steps / 4),
            "importance": 1.0 + steps % 3,
        }
    )
    options = {"windows": 3, "horizon": 2, "rounds": 5, **kwargs}
    if backend == "polars":
        lib = pytest.importorskip("polars")
        panel = lib.DataFrame(
            {name: series.to_numpy() for name, series in data.items()}
        )
        return fit_polars_boosted_cv(panel.lazy(), **options)
    return fit_boosted_cv(data, **options)


def _frame(table):
    """Compare data across backends without requiring Arrow."""
    return pd.DataFrame(
        {name: table[name].to_numpy() for name in table.columns}
    )


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_weighted_history(backend):
    """Compute the custom loss from retained rows, then average by issue."""
    reports = []

    def custom(actual, prediction, weight):
        assert np.isclose(weight.sum(), 1)
        loss = np.square(actual - prediction) @ weight
        actual[:] = prediction[:] = weight[:] = 0
        return loss

    def report(summary):
        reports.append(summary.pop("iteration"))
        summary["validation_custom"] = np.nan

    result = _fit(
        backend,
        eval_every=2,
        metric=custom,
        on_round=report,
        keep_predictions=True,
        horizon_weight=(2, 1),
        sample_weight="importance",
        fold_weight=(0, 1, 2),
    )
    assert reports == [2, 4, 5]
    history = _frame(result.history)
    predictions = _frame(result.stage_predictions)
    assert len(predictions) == 18
    assert history["iteration"].tolist() == reports
    expected = []
    details = []
    for _, rows in predictions.groupby("iteration"):
        losses = []
        for _, part in rows.groupby("origin"):
            assert part.horizon.tolist() == [1, 2]
            loss = np.average(
                np.square(part.actual - part.prediction),
                weights=part.sample_weight * np.array([2, 1]),
            )
            losses.append(loss)
        expected.append(np.average(losses, weights=(0, 1, 2)))
        details.extend(losses)
    np.testing.assert_allclose(history["validation_custom"], expected)
    np.testing.assert_allclose(result.folds["validation_custom"], details)
    assert result.best_iteration == reports[np.argmin(expected)]
    winner = predictions.loc[predictions.iteration == result.best_iteration]
    np.testing.assert_equal(
        winner.prediction.to_numpy(),
        result.validation_predictions["prediction"].to_numpy(),
    )


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_batches_match_full_curve(backend):
    """Skipped evaluations must not change how many trees grow."""
    full = _fit(backend)
    assert full.stage_predictions is None
    batched = _fit(backend, eval_every=2, fold_weight=(1e308,) * 3)
    np.testing.assert_allclose(
        batched.history["validation_mae"],
        _frame(full.history).validation_mae.iloc[[1, 3, 4]],
    )
    last = _fit(backend, eval_every=15)
    assert last.best_iteration == 5
    assert last.history["validation_mae"][0] == pytest.approx(
        full.history["validation_mae"][4]
    )


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_absolute_delta_and_patience(backend):
    """Require a strict improvement and count evaluations rather than trees."""
    losses = iter(np.repeat([7.0, 6.0, 4.0, 1.0], 3))
    result = _fit(
        backend,
        metric=lambda *_: next(losses),
        rounds=8,
        patience=1,
        eval_every=2,
        min_delta=1,
    )
    assert result.best_iteration == 2
    assert result.history["iteration"].to_list() == [2, 4]
    assert result.history["validation_custom"].to_list() == [7, 6]


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_stop_callback_refits_best_checkpoint(backend):
    """A callback can end a run early and preserve its earliest optimum."""
    result = _fit(
        backend, on_round=lambda row: row["iteration"] < 3, metric=lambda *_: 0
    )
    assert result.history["iteration"].to_list() == [1, 2, 3]
    assert result.best_iteration == 1
    assert result.fitted.predict()["prediction"].to_numpy().size == 2


@pytest.mark.parametrize(
    "options, message",
    [
        ({"fold_weight": [1, 2]}, "fold_weight"),
        ({"fold_weight": [1, 2, -1]}, "fold_weight"),
        ({"fold_weight": [1, np.inf, 2]}, "fold_weight"),
        ({"fold_weight": [False, 1, 1]}, "fold_weight"),
        ({"fold_weight": [0] * 3}, "fold_weight"),
        ({"eval_every": 0}, "eval_every"),
        ({"eval_every": True}, "eval_every"),
        ({"min_delta": -1}, "min_delta"),
        ({"min_delta": np.nan}, "min_delta"),
        ({"min_delta": False}, "min_delta"),
        ({"keep_predictions": 1}, "keep_predictions"),
        ({"on_round": False}, "on_round"),
        ({"on_round": lambda _: "stop"}, "on_round"),
        ({"metric": lambda *_: np.nan}, "finite real"),
        ({"metric": lambda *_: True}, "finite real"),
        ({"metric": lambda *_: 0, "direction": True}, "Custom"),
        ({"metric": lambda *_: 0, "direction_penalty": 1}, "Custom"),
    ],
)
def test_invalid_inputs(options, message):
    """Reject ambiguous controls and undefined custom losses."""
    with pytest.raises(ValueError, match=message):
        _fit("pandas", **options)


def test_extreme_custom_metric():
    """Averaging three maximal positive floats must stay finite."""
    bound = float(np.finfo(float).max)
    result = _fit("pandas", rounds=1, metric=lambda *_: bound)
    assert result.history["validation_custom"][0] == bound
