# SPDX-License-Identifier: SUL-1.0
"""Checks frozen neural and mixed importance against raw input changes."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")
pytest.importorskip("sklearn")


@pytest.fixture(scope="module", name="experiment")
def _experiment():
    """Trains both families on unequal histories with all four input roles."""
    rng = np.random.default_rng(23)
    frames = []
    dates = pd.date_range("2025-01-01", periods=35)
    for index, group in enumerate([7, 1, 2, 7]):
        time = dates[index:]
        signal, promo, noise = rng.normal(size=(3, len(time)))
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"shop{index}",
                    "ds": time,
                    "known_at": time - np.timedelta64(7, "D"),
                    "y": promo * 3 + np.roll(signal, 1) * 4 + index + noise,
                    "promo": promo,
                    "signal": signal,
                    "size": index**2,
                    "group": group,
                }
            )
        )
    data = pd.concat(frames, ignore_index=True)
    train = data[data.ds < dates[-2]]
    held = data[data.ds >= dates[-2]]
    predictor = forecast.Predictor(
        2,
        known=["promo"],
        past=["signal"],
        static=["size"],
        categorical=["group"],
        metric="mae",
    ).fit(
        train,
        models={
            "net": forecast.neural(
                context=4, hidden_size=4, epochs=1, calendar=False
            ),
            "linear": forecast.regression(strategy="direct", scale=False),
        },
        windows=1,
    )
    return predictor, train, held


def _loss(predictor, train, held, model="ensemble"):
    """Rebuilds every input from raw rows, without training the models again."""
    shifted = predictor.transfer(
        train.assign(unique_id=train.unique_id + "-new")
    )
    future = held.drop(columns="y").assign(unique_id=held.unique_id + "-new")
    result = shifted.predict(future, model=model)
    return np.abs(result.prediction.to_numpy() - held.y.to_numpy()).mean()


def test_neural_replacement(experiment):
    """Only the last observation of each past feature changes per ID."""
    predictor, train, held = experiment
    future = held.drop(columns="y")
    before = predictor.predict(future, model="net")
    report = predictor.feature_importance(
        held, model="net", method="replacement"
    ).set_index("feature")
    np.testing.assert_allclose(
        report.baseline, _loss(predictor, train, held, "net")
    )
    latest = train.copy()
    latest.loc[~train.unique_id.duplicated(keep="last"), "signal"] = (
        train.signal.median()
    )
    for name, modified, future in [
        ("signal", latest, held),
        ("size", train.assign(size=2.5), held),
        ("group", train.assign(group=7), held),
        ("promo", train, held.assign(promo=train.promo.median())),
    ]:
        assert report.loc[name, "perturbed"] == pytest.approx(
            _loss(predictor, modified, future, "net")
        )
    pd.testing.assert_frame_equal(
        predictor.predict(held.drop(columns="y"), model="net"), before
    )


def test_mixed_permutation(experiment, monkeypatch):
    """Checks that both models receive the same draw on sampled series."""
    predictor, train, held = experiment
    # Keep both weights positive regardless of the platform's optimizer.
    state = predictor._fit  # pylint: disable=protected-access
    monkeypatch.setattr(
        predictor,
        "_fit",
        dataclasses.replace(state, counts={"net": 1, "linear": 1}),
    )
    report = predictor.feature_importance(
        held.iloc[::-1], seed=0, repeats=1, subsample_size=3
    ).set_index("feature")
    # Seed zero samples shops 0, 1, 2 and reorders their values as 2, 0, 1.
    train = train[train.unique_id != "shop3"]
    held = held[held.unique_id != "shop3"]
    assert report.n_values.to_dict() == {
        "promo": 6,
        "signal": 3,
        "size": 3,
        "group": 3,
    }
    assert report.n_rows.eq(6).all()
    assert report.n_series.eq(3).all()
    np.testing.assert_allclose(report.baseline, _loss(predictor, train, held))
    donors = train.unique_id.map(
        {"shop0": "shop2", "shop1": "shop0", "shop2": "shop1"}
    )
    last = ~train.unique_id.duplicated(keep="last")
    for name in ("signal", "size", "group"):
        swapped = donors.map(train[last].set_index("unique_id")[name])
        changed = train.copy()
        if name == "signal":
            changed.loc[last, name] = swapped[last]
        else:
            changed[name] = swapped
        assert report.loc[name, "perturbed"] == pytest.approx(
            _loss(predictor, changed, held)
        )
    shuffled = held.assign(
        promo=np.random.default_rng(0).permutation(held.promo)
    )
    assert report.loc["promo", "perturbed"] == pytest.approx(
        _loss(predictor, train, shuffled)
    )


def test_release_check_precedes_sampling(experiment):
    """Rejects late inputs even on a series excluded by subsampling."""
    predictor, _, held = experiment
    late = held.copy()
    late.loc[late.unique_id == "shop3", "known_at"] = late.ds.min()
    with pytest.raises(ValueError, match="strictly before"):
        predictor.feature_importance(
            late, model="net", seed=0, subsample_size=3
        )
