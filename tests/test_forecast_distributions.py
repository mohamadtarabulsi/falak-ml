# SPDX-License-Identifier: SUL-1.0
"""End-to-end probability forecasts, label integrity and scoring rules."""

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy

from falak_ml import forecast


def _data(size=40):
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-02-01", periods=size),
            "y": np.arange(size, dtype=float),
        }
    )


def _samples(history, future, *, freq):
    assert freq == "D"
    assert "y" not in future
    last = history["y"].iloc[-1]
    rows = future[["unique_id", "ds"]]
    return pd.concat(
        [
            rows.assign(sample=i, prediction=last + delta)
            for i, delta in enumerate([-1, 0, 2, 2])
        ]
    ).iloc[::-1]


def _evaluation(**kwargs):
    return forecast.probabilistic(
        _data(), {"custom": _samples}, horizon=1, windows=2, **kwargs
    )


def test_sample_reference_scores():
    """Every scored date has residuals [-2, -1, 1, 1]."""
    frame = _evaluation()
    scores = forecast.distribution_scores(frame).iloc[0]
    assert scores["n"] == 2
    # CRPS = mean absolute error - half mean pairwise distance.
    assert scores["crps"] == pytest.approx(1.25 - 11 / 16)
    assert scores["brier"] == pytest.approx(0.25**2 + 0.25**2 + 0.5**2)
    probs = forecast.direction_probabilities(frame)
    np.testing.assert_allclose(probs["p_down"], 0.25)
    np.testing.assert_allclose(probs["p_flat"], 0.25)
    np.testing.assert_allclose(probs["p_up"], 0.5)


def test_mixed_sample_counts_and_overlapping_origins():
    """Every forecast counts once regardless of the number of paths."""
    data = pd.concat([_data().assign(unique_id=s) for s in ["x", "y"]])
    frame = forecast.probabilistic(
        data,
        {
            "small": forecast.npts_samples(num_samples=3),
            "large": forecast.npts_samples(num_samples=8),
        },
        horizon=2,
        windows=3,
        step=1,
    )
    scores = forecast.distribution_scores(
        frame.sample(frac=1, random_state=4), by=("unique_id", "horizon")
    )
    assert len(scores) == 8
    assert (scores["n"] == 3).all()
    for model in ["small", "large"]:
        selected = frame[frame["model"] == model]
        brute = []
        for _, rows in selected.groupby(["unique_id", "origin", "horizon"]):
            values = rows["prediction"].to_numpy()
            truth = rows["actual"].iloc[0]
            brute.append(
                np.abs(values - truth).mean()
                - 0.5 * np.abs(values[:, None] - values).mean()
            )
        assert scores.loc[scores["model"] == model, "crps"].mean() == (
            pytest.approx(np.mean(brute))
        )


def test_published_reference_and_bridge():
    """Pending dates enter the path but are excluded from scoring."""
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(2, unit="D")
    models = {"samples": _samples}
    live = forecast.probabilistic(data, models, horizon=3, max_history=10)
    assert len(live) == 12
    assert (live["bridge"] == 2).all()
    assert (live["n_train"] == 10).all()
    assert (live["reference"] == 37).all()
    assert "actual" not in live
    changed = data.copy()
    changed.loc[38:, "y"] = 999
    pd.testing.assert_frame_equal(
        live, forecast.probabilistic(changed, models, horizon=3, max_history=10)
    )
    probs = forecast.direction_probabilities(live)
    assert list(probs["horizon"]) == [1, 2, 3]
    with pytest.raises(ValueError, match="actual"):
        forecast.distribution_scores(live)


def test_path_sampler_and_direction():
    """The residual sampler carries the reference through to probabilities."""
    result = forecast.run(
        _data(), {"naive": forecast.model("naive")}, horizon=3, windows=3
    )
    paths = forecast.paths(result, model="naive")
    probs = forecast.direction_probabilities(paths)
    assert len(probs) == 3
    assert (probs["p_up"] == 1).all()


def test_quantile_order_and_pinball():
    """A deliberately crossing regressor is rearranged before scoring."""
    model = forecast.quantile_regression(
        (0.75, 0.25),
        estimator_factory=lambda q: dummy.DummyRegressor(
            strategy="constant", constant=41.0 - 4 * q
        ),
        scale=False,
    )
    rows = forecast.probabilistic(
        _data(), {"quantiles": model}, horizon=1, windows=1
    )
    assert list(rows["prediction"]) == [38.0, 40.0]
    table = forecast.distribution_scores(rows)
    assert list(table["pinball"]) == [0.25, 0.25]
    assert list(table["coverage"]) == [0.0, 1.0]
    with pytest.raises(ValueError, match="sample forecasts"):
        forecast.direction_probabilities(rows)


def test_actual_boosted_quantiles():
    model = forecast.quantile_regression((0.9, 0.1, 0.5))
    rows = forecast.probabilistic(_data(), {"boost": model}, horizon=2)
    assert len(rows) == 6
    assert (rows.groupby("ds")["prediction"].diff().dropna() >= 0).all()


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.drop(index=0),
        lambda r: r.assign(sample=1),
        lambda r: r.assign(sample=r["sample"] + 1),
        lambda r: r.assign(sample=0.5),
        lambda r: r.assign(quantile=0.5),
        lambda r: r.assign(model=None),
        lambda r: r.assign(prediction=np.inf),
        lambda r: r.assign(reference=np.arange(len(r))),
        lambda r: r.assign(actual=np.arange(len(r))),
        lambda r: r.assign(available_at=r["ds"] - pd.Timedelta(1, unit="D")),
        lambda r: r.drop(columns="origin"),
        lambda r: r.drop(columns="reference"),
        lambda r: r.iloc[:0],
    ],
)
def test_reject_invalid_distributions(change):
    with pytest.raises(ValueError):
        forecast.distribution_scores(change(_evaluation()))


@pytest.mark.parametrize("by", ["model", ("model",), ("horizon", "horizon")])
def test_invalid_groups(by):
    with pytest.raises(ValueError):
        forecast.distribution_scores(_evaluation(), by=by)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.iloc[:-1],
        lambda r: r.assign(sample=r["sample"] + 1),
        lambda r: r.assign(prediction=np.nan),
        lambda r: r.assign(ds=r["ds"] + pd.Timedelta(1, unit="D")),
        lambda r: r.assign(quantile=(4 - r["sample"]) / 5).drop(
            columns="sample"
        ),
    ],
)
def test_invalid_model_outputs(change):
    def broken(history, future, *, freq):
        return change(_samples(history, future, freq=freq))

    with pytest.raises(ValueError) as error:
        forecast.probabilistic(_data(), {"bad": broken}, horizon=2)
    assert "bad" in error.value.__notes__[0]


def test_require_stable_labels_and_one_output_type():
    def changing(history, future, *, freq):
        rows = _samples(history, future, freq=freq)
        return rows[rows["sample"] < 2 + len(history) % 2]

    with pytest.raises(ValueError, match="changed"):
        forecast.probabilistic(
            _data(), {"invalid": changing}, horizon=1, windows=2
        )
    with pytest.raises(ValueError, match="mix"):
        forecast.probabilistic(
            _data(),
            {"one": _samples, "two": forecast.npts_samples(quantiles=[0.5])},
            horizon=1,
        )


def test_invalid_settings():
    with pytest.raises(ValueError):
        forecast.probabilistic(_data(), None, horizon=1)
    with pytest.raises(ValueError):
        forecast.probabilistic(_data(), {"custom": _samples}, horizon=1, step=1)
    with pytest.raises(ValueError):
        forecast.quantile_regression(strategy="unknown")
    with pytest.raises(ValueError):
        forecast.quantile_regression(None)
