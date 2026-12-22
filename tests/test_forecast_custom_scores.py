# SPDX-License-Identifier: SUL-1.0
"""Independent decision costs, release windows and paired group reductions."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.custom_scores import custom_scores


def _stores():
    """Two stores with offsetting errors, issued at two origins."""
    days = pd.date_range("2025-02-01", periods=4)
    base = pd.DataFrame(
        {
            "unique_id": ["A", "A", "B", "B"] * 2,
            "origin": days[[0] * 4 + [2] * 4],
            "ds": days[[0, 1, 0, 1, 2, 3, 2, 3]],
            "horizon": [1, 2] * 4,
            "model": "base",
            "actual": [2.0, 6.0, 7.0, 3.0] * 2,
            "reference": [4.0] * 8,
            "prediction": [4.0] * 8,
        }
    )
    base["available_at"] = base.ds + pd.Timedelta(hours=3)
    other = base.assign(model="other", prediction=[3.0, 2.0, 6.0, 7.0] * 2)
    return base, other.iloc[::-1]


def _absolute(rows):
    return (rows.actual - rows.prediction).abs()


def _score(*frames, **options):
    return custom_scores(*frames, metrics={"mae": _absolute}, **options)


def test_priorities_and_scalar_callbacks():
    """Calculate fees, a maximum and the paired advantage by hand."""
    base, other = _stores()
    report = custom_scores(
        base,
        other,
        metrics={
            "fee": lambda rows: np.maximum(
                3 * (rows.actual - rows.prediction),
                rows.prediction - rows.actual,
            ),
            "peak": lambda rows: _absolute(rows).max(),
            "gain": lambda rows: np.dot(
                rows.weight, (rows.actual - rows.benchmark).abs()
            )
            - np.dot(rows.weight, _absolute(rows)),
        },
        baseline="base",
        series_weight={"A": 2, "B": 1},
        horizon_weight=(1, 3),
        by=("origin",),
    ).set_index("model")
    # A1, A2, B1, B2 have priorities 2, 6, 1, 3.
    assert report.loc["other"].fee.tolist() == pytest.approx([89 / 12] * 2)
    assert report.loc["other"].gain.tolist() == pytest.approx([-17 / 12] * 2)
    assert report.loc["other"].peak.tolist() == [4, 4]
    assert report.loc["base"].gain.tolist() == pytest.approx([0, 0])
    assert (report.n == 4).all() and (report.n_targets == 4).all()


@pytest.mark.parametrize(
    ("aggregate", "reduction", "errors"),
    [
        ((), "sum", [2.0, 2.5]),
        (("unique_id",), "sum", [1.0, 0.0]),
        (("horizon",), "sum", [1.0, 3.0]),
        (("horizon",), "mean", [0.5, 1.5]),
        (("horizon",), "max", [2.5, 1.5]),
        (("horizon",), "min", [1.5, 1.5]),
        (("unique_id", "horizon"), "sum", [2.0, 0.0]),
        (("horizon", "unique_id"), lambda x: x[-1] - x[0], [1.0, 3.0]),
    ],
)
def test_reduce_before_loss(aggregate, reduction, errors):
    """A portfolio offsets forecast errors that are costly to each store."""
    base, other = _stores()
    together = pd.concat([other, base])
    result = _score(together, aggregate=aggregate, reduction=reduction)
    assert result.model.tolist() == ["base", "other"]
    assert result.mae.tolist() == pytest.approx(errors)
    assert result.n.tolist() == [8 // (2 ** len(aggregate))] * 2
    assert result.n_targets.tolist() == [8, 8]


def test_only_complete_releases_and_normalized_priorities():
    """A late release excludes its basket even if other labels are ready."""
    base, other = _stores()
    cutoff = pd.Timestamp("2025-02-10")
    for frame in (base, other):
        frame.loc[1, "available_at"] = cutoff
        frame.loc[1, "actual"] = np.nan
        frame["do_not_use"] = "future annotation"
        frame.attrs["later"] = np.ones(5)
        frame.index.name = "origin"
        frame.columns.name = "future annotation"

    def audit(rows):
        assert "do_not_use" not in rows and "model" not in rows
        assert not rows.attrs and rows.index.equals(pd.RangeIndex(len(rows)))
        assert rows.columns.name is None
        assert rows.available_at.max() < cutoff
        assert rows.n_targets.tolist() == [2, 2, 2]
        assert rows.weight.tolist() == pytest.approx([0.2, 0.2, 0.6])
        assert rows.benchmark.tolist() == [8, 8, 8]
        assert rows.reference.tolist() == [8, 8, 8]
        assert (
            rows.ds.tolist()
            == pd.to_datetime(
                ["2025-02-01", "2025-02-03", "2025-02-04"]
            ).tolist()
        )
        rows["actual"] = 999
        return 123

    report = custom_scores(
        base,
        other,
        metrics={"audit": audit, "mae": _absolute},
        aggregate=("unique_id",),
        baseline="base",
        horizon_weight=(1, 3),
        as_of=cutoff,
    )
    assert report.mae.tolist() == [1.0, 0.0]
    assert report.audit.tolist() == [123, 123]
    assert base.actual.max() == 7
    partial = _score(base, other, as_of=cutoff)
    assert partial.n.tolist() == [7, 7]
    complete = _score(
        base, other, as_of=cutoff, aggregate=("unique_id", "horizon")
    )
    assert complete.n_targets.tolist() == [4, 4]


def test_staggered_shifts_and_zero_weights():
    """Keep only the late series and reject partial calendars for totals."""
    base, _ = _stores()
    base = base.loc[[0, 1, 6, 7]].drop(columns="reference")

    def check(rows):
        assert "reference" not in rows and "horizon" not in rows
        assert rows.unique_id.tolist() == ["B"]
        assert rows.ds.iloc[0] == pd.Timestamp("2025-02-04")
        return rows.actual - rows.prediction

    report = custom_scores(
        base,
        metrics={"gap": check},
        aggregate=("horizon",),
        series_weight={"A": 0, "B": 1},
    )
    assert report.gap.tolist() == [2]
    with pytest.raises(ValueError, match="aligned"):
        _score(base, aggregate=("unique_id",))
    with pytest.raises(ValueError, match="positive weight"):
        _score(base, as_of="2025-02-03", series_weight={"A": 0, "B": 1})
    with pytest.raises(ValueError, match="complete published"):
        _score(base, as_of="2025-02-02", aggregate=("horizon",))


def test_mixed_forecasts_use_marginal_medians():
    """Compare a point, sample median and quantile median after reduction."""
    base, other = _stores()
    draws = pd.concat(
        [
            other.assign(sample=i, prediction=other.prediction + shift)
            for i, shift in enumerate([-1, 1])
        ]
    ).drop(columns="reference")
    quantiles = pd.concat(
        [
            base.assign(
                model="quantile", quantile=q, prediction=base.prediction + shift
            )
            for q, shift in [(0.1, -3), (0.5, 0), (0.9, 6)]
        ]
    )
    scores = _score(base, draws, quantiles, aggregate=("unique_id",))
    assert scores.mae.tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="0.5"):
        _score(quantiles[quantiles["quantile"] != 0.5])
    with pytest.raises(ValueError, match="metadata"):
        draws.iloc[0, draws.columns.get_loc("actual")] = 0.0
        _score(draws)


def test_alignment_and_leakage_checks_precede_callbacks():
    """Reject incomplete forecast grids and conflicting released outcomes."""
    base, other = _stores()
    with pytest.raises(ValueError, match="same series"):
        _score(base, other.iloc[1:])
    with pytest.raises(ValueError, match="complete horizons"):
        _score(other.iloc[1:], aggregate=("horizon",))
    with pytest.raises(ValueError, match="Conflicting actual"):
        _score(base, other.assign(actual=1), aggregate=("unique_id",))
    with pytest.raises(ValueError, match="train_end"):
        _score(base.assign(train_end=base.origin))
    with pytest.raises(ValueError, match="Conflicting reference"):
        _score(base, other.assign(reference=10))
    with pytest.raises(ValueError, match="Duplicate"):
        _score(pd.concat([base, base]))
    with pytest.raises(ValueError, match="aligned"):
        base.loc[1, "ds"] += pd.Timedelta(hours=1)
        _score(base, aggregate=("unique_id",))


@pytest.mark.parametrize(
    "options",
    [
        {"aggregate": ("origin",)},
        {"aggregate": ("horizon",), "by": ("horizon",)},
        {"aggregate": ("unique_id",), "series_weight": {"A": 1, "B": 2}},
        {"aggregate": ("horizon",), "horizon_weight": (1, 1)},
        {"aggregate": ("horizon",), "reduction": "median"},
        {"aggregate": ("horizon",), "reduction": lambda x: np.nan},
        {"aggregate": ("horizon",), "reduction": lambda x: x},
        {"reduction": "mean"},
        {"baseline": "missing"},
        {"series_weight": {"A": 1e-300, "B": 1e300}},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        _score(_stores()[0], **options)


@pytest.mark.parametrize(
    "metrics",
    [
        {},
        {"n": _absolute},
        {"bad name ": _absolute},
        {"actual": "not callable"},
        {"missing": lambda x: np.nan},
        {"sized": lambda x: [1, 2]},
        {"labels": lambda x: x.actual.iloc[::-1]},
        {"invalid": lambda x: "ok"},
        {"huge": lambda x: np.exp(1000.0)},
    ],
)
def test_reject_invalid_metrics(metrics):
    with pytest.raises(ValueError):
        custom_scores(_stores()[0], metrics=metrics)


def test_deterministic_reductions():
    counter = iter(range(100))

    def changing(_):
        return next(counter)

    with pytest.raises(ValueError, match="deterministic"):
        _score(*_stores(), aggregate=("horizon",), reduction=changing)


def test_actual_runner_parity():
    """Match the standard weighted report on real held-out model forecasts."""
    demand = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=28),
            "y": [4, 3, 5, 5, 6, 7, 3] * 4,
        }
    )
    models = {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)}
    history = forecast.backtest(
        demand, models, horizon=3, windows=3, level=None
    )
    options = dict(by=("horizon",), horizon_weight=(1, 2, 1))
    usual = forecast.weighted_scores(history, **options)
    custom = _score(history, **options)
    pd.testing.assert_frame_equal(
        custom.drop(columns="n_targets"),
        usual[["model", "horizon", "n", "mae"]],
    )
