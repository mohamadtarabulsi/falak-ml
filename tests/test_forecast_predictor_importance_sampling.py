# SPDX-License-Identifier: SUL-1.0
"""Verifies sampled importance and its uncertainty on frozen forecasts."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast import _importance_sampling

pytest.importorskip("sklearn")
# The promotion explains nearly all daily changes, so its effect stands out.
pytestmark = pytest.mark.filterwarnings(
    "ignore::falak_ml.forecast.LeakageWarning"
)


@pytest.fixture(scope="module", name="experiment")
def _experiment():
    """Fits a direct model to stores with different promotion calendars."""
    dates = pd.date_range("2025-01-01", periods=50)
    panel = pd.MultiIndex.from_product(
        [list("ABCDEFGH"), dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    rng = np.random.default_rng(484)
    panel["size"] = np.repeat(np.arange(8), len(dates))
    panel["promo"] = rng.normal(size=len(panel))
    panel["known_at"] = panel.ds - pd.Timedelta(7, "D")
    panel["y"] = 8 * panel.promo + panel["size"] + rng.normal(size=len(panel))
    predictor = forecast.Predictor(
        3, known=["promo"], static=["size"], metric="mae"
    ).fit(
        panel[panel.ds < dates[-3]],
        models={"linear": forecast.regression(strategy="direct", scale=False)},
        windows=2,
    )
    return predictor, panel[panel.ds >= dates[-3]].reset_index(drop=True)


def _sample(test, seed=8):
    """Uses an independent stream from the one used for permutation draws."""
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    return sorted(rng.choice(test.unique_id.unique(), 3, replace=False))


@pytest.mark.parametrize("relative", [False, True])
def test_paired_loss_and_interval(experiment, relative):
    """Replays the named model's loss on the same holdout and shuffles."""
    model, test = experiment
    selected = _sample(test)
    member = model.get_model("linear").subset(selected)
    subset = test[test.unique_id.isin(selected)]
    future = subset.drop(columns="y")

    def loss(plan):
        points = member.predict(future=plan).prediction.to_numpy()
        return np.abs(points - subset.y.to_numpy()).mean()

    baseline = loss(future)
    rng = np.random.default_rng(8)
    losses = np.array(
        [
            loss(future.assign(promo=rng.permutation(future.promo.to_numpy())))
            for _ in range(6)
        ]
    )
    changes = (losses - baseline) / (baseline if relative else 1)
    lower, upper = stats.t.interval(
        0.9, len(changes) - 1, loc=changes.mean(), scale=stats.sem(changes)
    )
    report = model.feature_importance(
        test.iloc[::-1],
        model="linear",
        features=["promo"],
        seed=8,
        subsample_size=3,
        repeats=6,
        relative=relative,
        confidence_level=0.9,
    ).iloc[0]
    assert report.baseline == pytest.approx(baseline)
    assert report.perturbed == pytest.approx(losses.mean())
    assert report.importance == pytest.approx(changes.mean())
    assert report.stddev == pytest.approx(changes.std())
    assert report.standard_error == pytest.approx(stats.sem(changes))
    assert report.confidence_level == 0.9
    assert report.ci_lower == pytest.approx(lower)
    assert report.ci_upper == pytest.approx(upper)
    assert report.n_series == 3
    assert report.n_rows == report.n_values == 9
    assert report.relative == relative
    assert not report.stopped_early


def test_budget_finishes_whole_rounds(experiment, monkeypatch):
    """Compares a deterministic cutoff with the first two full draws."""
    model, test = experiment
    clock = iter((100, 101, 104))
    monkeypatch.setattr(
        "falak_ml.forecast._budget.perf_counter", lambda: next(clock)
    )
    original = model.predict(test.drop(columns="y"))
    timed = model.feature_importance(
        test, repeats=8, seed=41, subsample_size=4, time_limit=3
    )
    assert timed.stopped_early.all()
    assert timed.repeats.tolist() == [2, 2]
    assert timed.n_values.tolist() == [12, 4]
    both = model.feature_importance(
        test, repeats=2, seed=41, subsample_size=4, features=["size", "promo"]
    )
    assert not both.stopped_early.any()
    pd.testing.assert_frame_equal(
        timed.assign(stopped_early=False),
        both.iloc[::-1].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        model.predict(test.drop(columns="y")), original
    )


def test_subset_validates_all_releases_and_uses_only_sampled_donors(experiment):
    """Unsampled plans never enter a shuffle and must still pass the guard."""
    model, test = experiment
    excluded = ~test.unique_id.isin(_sample(test))

    def report(data):
        return model.feature_importance(
            data, repeats=2, subsample_size=3, seed=8
        )

    changed = test.copy()
    changed.loc[excluded, ["promo", "y"]] = -10000
    pd.testing.assert_frame_equal(report(test), report(changed))
    changed.loc[excluded, "known_at"] = model.origin
    with pytest.raises(ValueError, match="strictly before"):
        report(changed)


@pytest.mark.parametrize("method", ["replacement", "permutation"])
def test_one_draw_has_no_monte_carlo_interval(experiment, method):
    """A single substitution gives an estimate but no variance estimate."""
    model, test = experiment
    report = model.feature_importance(
        test,
        method=method,
        repeats=1,
        subsample_size=100,
    )
    assert (report.n_series == 8).all()
    assert (report.stddev == 0).all()
    assert report[["standard_error", "ci_lower", "ci_upper"]].isna().all().all()
    assert not report.stopped_early.any()


def test_zero_loss_requires_absolute_scale(experiment):
    """An exact baseline remains scorable as an absolute error difference."""
    model, test = experiment
    points = model.predict(test.drop(columns="y")).prediction.to_numpy()
    exact = test.assign(y=points)
    with pytest.raises(ValueError, match="positive baseline"):
        model.feature_importance(exact, relative=True)
    report = model.feature_importance(exact, repeats=2)
    assert (report.baseline == 0).all()
    assert (report.importance > 0).all()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("subsample_size", False),
        ("subsample_size", 0),
        ("subsample_size", 1.5),
        ("time_limit", np.inf),
        ("time_limit", -1),
        ("relative", 1),
        ("confidence_level", 1),
        ("confidence_level", 0),
        ("confidence_level", np.nan),
        ("confidence_level", np.timedelta64(1, "ns")),
    ],
)
def test_invalid_controls(experiment, name, value):
    """Rejects invalid limits and uncertainty requests explicitly."""
    model, test = experiment
    with pytest.raises(ValueError, match=name):
        model.feature_importance(test, **{name: value})


def test_replacement_reference_is_frozen_before_sampling(experiment):
    """A single sampled shop still uses all stores' median training size."""
    model, test = experiment
    rng = np.random.default_rng(np.random.SeedSequence(8).spawn(1)[0])
    ids = list(rng.choice(test.unique_id.unique(), 1, replace=False))
    member = model.get_model("linear").subset(ids)
    subset = test[test.unique_id.isin(ids)]
    changed = member.predict(
        future=subset.drop(columns="y"),
        before_predict=lambda inputs: inputs.assign(static_size=3.5),
    )
    expected = np.abs(changed.prediction.to_numpy() - subset.y.to_numpy())
    report = model.feature_importance(
        test,
        model="linear",
        features=["size"],
        method="replacement",
        seed=8,
        subsample_size=1,
        repeats=9,
    ).iloc[0]
    assert report.n_series == report.n_values == report.repeats == 1
    assert not report.stopped_early
    assert report.perturbed == pytest.approx(expected.mean())
    assert report.importance > 0


def test_large_representable_changes_and_relative_overflow():
    """Avoids overflowing the variance calculation on finite loss changes."""
    options = _importance_sampling.Options(
        "permutation", 4, 3, None, None, True, 0.95
    )
    result = options.summarize(1, [1e250, 2e250, 3e250, 4e250])
    assert result["importance"] == pytest.approx(2.5e250)
    assert result["standard_error"] == pytest.approx(
        stats.sem([1, 2, 3, 4]) * 1e250
    )
    with pytest.raises(ValueError, match="numeric range"):
        options.summarize(1e-200, [1e200] * 4)
