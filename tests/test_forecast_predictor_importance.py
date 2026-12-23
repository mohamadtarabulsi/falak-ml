# SPDX-License-Identifier: SUL-1.0
"""Checks held-out predictor importance against independent perturbations."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")
# The promotion explains nearly all daily changes, so its effect stands out.
pytestmark = pytest.mark.filterwarnings(
    "ignore::falak_ml.forecast.LeakageWarning"
)


def _panel():
    """Builds staggered groups with a scheduled promotion and delayed signal."""
    rng = np.random.default_rng(42)
    parts = []
    for index, group in enumerate(("A", "B", "A", "C")):
        dates = pd.date_range("2025-01-01", periods=60)[index:]
        promo, signal = rng.normal(size=(2, len(dates)))
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": f"shop{index}",
                    "ds": dates,
                    "promo": promo,
                    "known_at": dates - pd.Timedelta(7, "D"),
                    "size": index**2,
                    "group": group,
                    "signal": signal,
                    "y": promo * 8
                    + np.roll(signal, 1)
                    + index**2
                    + (group == "A") * 6,
                }
            )
        )
    panel = pd.concat(parts, ignore_index=True)
    held_out = panel.ds > panel.ds.max() - pd.Timedelta(3, "D")
    return panel[~held_out], panel[held_out]


def _fit(train, **kwargs):
    """Fits one unscaled direct model with each supported feature role."""
    return forecast.Predictor(
        3,
        known=["promo"],
        past=["signal"],
        static=["size"],
        categorical=["group"],
        **kwargs,
    ).fit(
        train,
        models={"linear": forecast.regression(strategy="direct", scale=False)},
        windows=2,
    )


def test_only_active_and_announced_inputs_can_donate_values():
    """Hand shuffles two enabled leads and leaves the other one unavailable."""
    train, held_out = _panel()
    model = _fit(train, metric="mae", known_by_horizon={2: ()})
    active = held_out.ds != model.origin + pd.Timedelta(1, "D")
    held_out.loc[~active, ["promo", "known_at"]] = [np.nan, pd.NaT]
    shuffled = held_out.copy()
    rng = np.random.default_rng(343)
    expected = []
    for _ in range(4):
        shuffled.loc[active, "promo"] = rng.permutation(
            held_out.loc[active, "promo"].to_numpy()
        )
        expected.append(model.evaluate(shuffled).mae.iloc[0])
    report = model.feature_importance(
        held_out.iloc[::-1], features=["promo"], seed=343, repeats=4
    ).iloc[0]
    baseline = model.evaluate(held_out).mae.iloc[0]
    assert report.baseline == pytest.approx(baseline)
    assert report.perturbed == pytest.approx(np.mean(expected))
    assert report.importance == pytest.approx(np.mean(expected) - baseline)
    assert report.importance > 0
    assert report.stddev == pytest.approx(np.std(expected))
    assert report.repeats == 4
    assert report.n_values == 8
    held_out.loc[active, "known_at"] = model.origin
    with pytest.raises(ValueError, match="strictly before"):
        model.feature_importance(held_out, features=["size"])


def test_negative_importance_and_single_series_replacement():
    """A wrong promotion plan raises loss against a known neutral forecast."""
    train, held_out = _panel()
    train = train[train.unique_id == "shop0"]
    held_out = held_out[held_out.unique_id == "shop0"]
    model = _fit(train, metric="mae")
    neutral = held_out.drop(columns="y").assign(promo=train.promo.median())
    actuals = held_out.assign(y=model.predict(neutral).prediction.to_numpy())
    report = model.feature_importance(
        actuals, method="replacement", model="linear"
    ).set_index("feature")
    assert report.loc["promo", "baseline"] > 0
    assert report.loc["promo", "perturbed"] == pytest.approx(0)
    assert report.loc["promo", "importance"] == pytest.approx(
        -report.loc["promo", "baseline"]
    )
    assert report.repeats.eq(1).all()
    assert report.stddev.eq(0).all()
    assert report.model.eq("linear").all()
    assert report.loc["size", "importance"] == 0


@pytest.mark.parametrize("method", ["permutation", "replacement"])
def test_context_matches_direct_feature_hooks(method):
    """Checks one-hot blocks and medians using independent estimator inputs."""
    train, held_out = _panel()
    predictor = _fit(train, metric="mae")
    model = predictor.get_model("linear")
    before = predictor.predict(held_out.drop(columns="y"))
    results = predictor.feature_importance(
        held_out, method=method, repeats=1, seed=37
    ).set_index("feature")
    assert list(results.index) == ["promo", "signal", "size", "group"]
    for name, columns, replacement in (
        ("signal", ["past_signal"], train.signal.median()),
        ("size", ["static_size"], 2.5),
        ("group", [f"category_group={x}" for x in "ABC"], [1, 0, 0]),
    ):

        def change(inputs, cols=columns, neutral=replacement):
            out = inputs.copy()
            values = out[cols].to_numpy()
            if method == "replacement":
                out[cols] = np.broadcast_to(neutral, values.shape)
            else:
                out[cols] = np.random.default_rng(37).permutation(values)
            return out

        altered = model.predict(
            future=held_out.drop(columns="y"), before_predict=change
        )
        expected = abs(altered.prediction - held_out.y.to_numpy()).mean()
        assert results.loc[name, "perturbed"] == pytest.approx(expected)
        assert results.loc[name, "n_values"] == 4
    pd.testing.assert_frame_equal(
        before, predictor.predict(held_out.drop(columns="y"))
    )


def test_ensemble_uses_original_votes_and_objective():
    """Checks a frozen multi-candidate blend with no known future inputs."""
    train, held_out = _panel()
    predictor = forecast.Predictor(3, static=["size"]).fit(train, windows=2)
    weights = predictor.weights
    board = predictor.evaluate(held_out)
    expected = board.set_index("model").loc["ensemble", "loss"]
    report = predictor.feature_importance(held_out, repeats=2)
    assert report.loc[0, "metric"] == "loss"
    assert report.loc[0, "baseline"] == pytest.approx(expected)
    assert predictor.weights == weights
    assert report.equals(
        predictor.feature_importance(held_out.assign(size=-1), repeats=2)
    )


def test_inputs_that_no_model_reads_need_no_forecast():
    """Models of single series only receive the known inputs."""
    train, test = _panel()
    calls = []

    def promoted(history, future, *, freq):
        calls.append((len(history), freq))
        return future[["unique_id", "ds"]].assign(prediction=future.promo * 8)

    models = {
        "promoted": promoted,
        "linear": forecast.regression(strategy="direct", scale=False),
    }
    predictor = forecast.Predictor(
        3,
        known=["promo"],
        past=["signal"],
        static=["size"],
        categorical=["group"],
    ).fit(train, models, windows=2, weights={"promoted": 1.0})
    calls.clear()
    unread = ["signal", "size", "group"]
    report = predictor.feature_importance(test, repeats=3).set_index("feature")
    assert len(calls) == 4  # The original forecast and three shuffled plans.
    assert (report.loc[unread, ["importance", "stddev"]] == 0).all(axis=None)
    assert (report["repeats"] == 3).all()
    assert report.loc["promo", "importance"] > 0
    # A blend with one model that reads these inputs does depend on them.
    counts = {"promoted": 1, "linear": 1}
    # pylint: disable-next=protected-access
    predictor._fit = dataclasses.replace(predictor._fit, counts=counts)
    report = predictor.feature_importance(test, repeats=3).set_index("feature")
    assert (report.loc[unread, "importance"] != 0).all()


def test_saved_and_updated_state(tmp_path):
    """Ensures updates use the new release and keep the original fit frozen."""
    train, held_out = _panel()
    predictor = _fit(train, direction=True, metric="mae")
    path = tmp_path / "saved.falak"
    predictor.save(path)
    loaded = forecast.Predictor.load(path)
    future = held_out.assign(ds=held_out.ds + pd.Timedelta(3, "D"))
    with pytest.raises(ValueError, match="future ID"):
        loaded.feature_importance(future)
    predictor.update(held_out)
    loaded.update(held_out)
    report = loaded.feature_importance(future, method="replacement")
    assert report.metric.eq("miss_rate").all()
    assert report.equals(
        predictor.feature_importance(future, method="replacement")
    )
    with pytest.raises(ValueError, match="future ID"):
        loaded.feature_importance(held_out)


def test_invalid_requests():
    """Rejects missing, repeated or hidden inputs and malformed controls."""
    train, held_out = _panel()
    model = _fit(train)
    for options, message in (
        ({"features": []}, "at least one"),
        ({"features": ["signal", "signal"]}, "distinct"),
        ({"features": ["y"]}, "declared"),
        ({"features": "promo"}, "sequence"),
        ({"method": "refit"}, "method"),
        ({"seed": True}, "seed"),
        ({"seed": -1}, "seed"),
        ({"repeats": 0}, "repeats"),
        ({"model": "absent"}, "Unknown model"),
    ):
        with pytest.raises((TypeError, ValueError), match=message):
            model.feature_importance(held_out, **options)
